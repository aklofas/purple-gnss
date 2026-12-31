/* The navigation data decode of one GPS L1 C/A channel: the model's decoder (fpga/model,
   fpgamodel.nav) in C, function for function. See nav.h. */
#include "nav.h"

#include <string.h>

#include "loop.h"

#define WORD_MASK 0x3FFFFFFFu /* a word's 30 bits */
#define DATA_BITS 24u         /* its data bits, before the six of parity */
/* a subframe and the TLM and HOW of the next: what a pair of headers spans */
#define PAIR_BITS (NAV_SUBFRAME_BITS + 2u * NAV_WORD_BITS)

_Static_assert(PAIR_BITS + 2u == NAV_HISTORY_BITS, "a pair of headers and the two bits before it");
_Static_assert(NAV_RING_BITS >= NAV_HISTORY_BITS && (NAV_RING_BITS & (NAV_RING_BITS - 1u)) == 0,
               "the ring holds the history, its size a power of two");

static void start_over(struct nav *v, uint64_t start)
{
    v->start = start;
    v->prev = 0;
    for (unsigned k = 0; k < NAV_EPOCHS_PER_BIT; k++)
        v->counts[k] = 0;
    v->phase = -1;
    v->others = 0;
    v->bit0 = 0;
    v->acc = 0;
    v->nbits = 0;
    v->framed = false;
    v->frame_inv = false;
    v->frame_start = 0;
    v->frame_count = 0;
    v->tagged = false;
    v->inverted = false;
    v->tag_dump = 0;
    v->tag_ms = 0;
    v->chain = false;
    v->chain_end = -1;
}

void nav_init(struct nav *v, uint32_t prn)
{
    memset(v, 0, sizeof *v);
    v->prn = prn;
    start_over(v, NAV_BIT_START);
}

/* The bit number `b` of the stream, as received: one of the last NAV_HISTORY_BITS. */
static unsigned bit_at(const struct nav *v, uint64_t b)
{
    return v->ring[(b & (NAV_RING_BITS - 1u)) >> 3] >> (b & 7u) & 1u;
}

/* The word of 30 bits that begins at bit `b`, the first bit the highest. */
static uint32_t word_at(const struct nav *v, uint64_t b)
{
    uint32_t word = 0;

    for (unsigned i = 0; i < NAV_WORD_BITS; i++)
        word = word << 1 | bit_at(v, b + i);
    return word;
}

/* The two bits before bit `b` in the polarity `inv`, which the parity of a word that
   begins there chains from; zeros where the stream has not two bits before it. */
static void before(const struct nav *v, uint64_t b, unsigned inv, unsigned *d29, unsigned *d30)
{
    *d29 = b >= 2 ? bit_at(v, b - 2) ^ inv : 0u;
    *d30 = b >= 2 ? bit_at(v, b - 1) ^ inv : 0u;
}

/* Whether a word's six parity bits are those of its data and of the two last bits of the
   word before it. */
static bool parity_ok(uint32_t word, unsigned d29, unsigned d30)
{
    const uint32_t data = nav_data(word, d30);
    uint32_t parity = 0;

    for (unsigned k = 0; k < 6; k++) {
        uint32_t x = data & NAV_PARITY_TAPS[k];

        x ^= x >> 16;
        x ^= x >> 8;
        x ^= x >> 4;
        x ^= x >> 2;
        x ^= x >> 1;
        parity = parity << 1 | ((x ^ (NAV_PARITY_D29[k] ? d29 : d30)) & 1u);
    }
    return parity == (word & (WORD_MASK >> DATA_BITS));
}

/* The count and the subframe ID a HOW's data bits carry. */
static uint32_t how_count(uint32_t data) { return data >> 7; }
static uint32_t how_id(uint32_t data) { return data >> 2 & 7u; }

/* The data bits of the HOW of a subframe that begins at bit `b`, read in the polarity
   `inv`; false unless its TLM and its HOW pass parity. */
static bool how_at(const struct nav *v, uint64_t b, unsigned inv, uint32_t *data)
{
    const uint32_t flip = inv ? WORD_MASK : 0u;
    const uint32_t tlm = word_at(v, b) ^ flip, how = word_at(v, b + NAV_WORD_BITS) ^ flip;
    unsigned d29, d30;

    before(v, b, inv, &d29, &d30);
    if (!parity_ok(tlm, d29, d30) || !parity_ok(how, tlm >> 1 & 1u, tlm & 1u))
        return false;
    *data = nav_data(how, tlm & 1u);
    return true;
}

/* Take the word that begins at bit `b`, whose last dump is `end`, into the chain of words
   or break the chain on it. */
static void word(struct nav *v, uint64_t b, uint64_t end)
{
    const uint32_t w = word_at(v, b);
    unsigned d29, d30;
    bool passes;

    before(v, b, 0, &d29, &d30);
    passes = parity_ok(w, d29, d30);
    if ((b - v->frame_start) % NAV_SUBFRAME_BITS == 0) {
        const uint32_t head = w >> (NAV_WORD_BITS - 8u);

        v->chain = passes && (head == NAV_PREAMBLE || head == (NAV_PREAMBLE ^ 0xFFu));
        if (v->chain)
            v->inverted = head != NAV_PREAMBLE;
    } else if (!passes) {
        v->chain = false;
    }
    if (v->chain)
        v->chain_end = (int64_t)end;
}

/* Decode the block that begins at bit `p` and must carry `count`: every word passes
   parity, it begins with the preamble, its ID is 1 to 5, a subframe 4 or 5 carries the
   data ID 01, words 3 to 10 of a subframe 1 to 3 are not all zeros or all ones as
   received, and its HOW says the time `count` says. */
static uint32_t decode(struct nav *v, uint64_t p, uint32_t count, struct nav_step *out)
{
    const uint32_t flip = v->frame_inv ? WORD_MASK : 0u;
    uint32_t words[NAV_WORDS], data[NAV_WORDS], id, turn;
    unsigned d29, d30, c29, c30;
    bool turned, flat;

    before(v, p, v->frame_inv, &d29, &d30);
    c29 = d29;
    c30 = d30;
    for (unsigned w = 0; w < NAV_WORDS; w++) {
        words[w] = word_at(v, p + NAV_WORD_BITS * w) ^ flip;
        if (!parity_ok(words[w], c29, c30))
            return 0;
        data[w] = nav_data(words[w], c30);
        c29 = words[w] >> 1 & 1u;
        c30 = words[w] & 1u;
    }
    if (data[0] >> (DATA_BITS - 8u) != NAV_PREAMBLE)
        return 0;
    id = how_id(data[1]);
    if (id < 1 || id > 5)
        return 0;
    if (id >= 4 && data[2] >> (DATA_BITS - 2u) != 1)
        return 0;
    flat = words[2] == 0 || words[2] == WORD_MASK;
    for (unsigned w = 3; w < NAV_WORDS; w++)
        flat = flat && words[w] == words[2];
    if (id <= 3 && flat)
        return 0;
    /* parity is a weak code: a block can pass it with a changed count. The count itself
       is compared, not its time: a HOW can hold a count past the week's last */
    if (how_count(data[1]) != count)
        return 0;

    turned = !(words[0] >> (NAV_WORD_BITS - 1u)); /* against the polarity of the frame */
    turn = turned ? WORD_MASK : 0u;
    out->has_block = 1;
    out->block.prn = v->prn;
    out->block.first_dump = v->bit0 + p * NAV_EPOCHS_PER_BIT;
    out->block.sf_id = (uint8_t)id;
    out->block.tow_count = count;
    out->block.d29 = (uint8_t)(d29 ^ turned);
    out->block.d30 = (uint8_t)(d30 ^ turned);
    for (unsigned w = 0; w < NAV_WORDS; w++)
        out->block.words[w] = words[w] ^ turn;
    v->inverted = v->frame_inv != turned;
    if (v->tagged)
        return NAV_EV_BLOCK;
    v->tagged = true;
    v->tag_dump = v->bit0 + v->frame_start * NAV_EPOCHS_PER_BIT;
    v->tag_ms = 1000u * nav_tow_s(v->frame_count);
    return NAV_EV_BLOCK | NAV_EV_TAG;
}

/* Take a bit, whose last dump is `n`. */
static uint32_t bit(struct nav *v, unsigned value, uint64_t n, struct nav_step *out)
{
    uint32_t events = 0;
    uint64_t p;

    v->ring[(v->nbits & (NAV_RING_BITS - 1u)) >> 3] &= (uint8_t)~(1u << (v->nbits & 7u));
    v->ring[(v->nbits & (NAV_RING_BITS - 1u)) >> 3] |= (uint8_t)(value << (v->nbits & 7u));
    v->nbits++;
    if (v->framed && v->nbits > v->frame_start) {
        const uint64_t since = v->nbits - v->frame_start;

        if (since % NAV_WORD_BITS == 0)
            word(v, v->nbits - NAV_WORD_BITS, n);
        if (since % NAV_SUBFRAME_BITS == 0) {
            const uint64_t index = since / NAV_SUBFRAME_BITS - 1u;

            events |= decode(v, v->nbits - NAV_SUBFRAME_BITS,
                             (uint32_t)((v->frame_count + index) % NAV_TOW_COUNTS), out);
        }
    }
    if (v->nbits < PAIR_BITS)
        return events;
    p = v->nbits - PAIR_BITS; /* where the pair of headers that ends here begins */
    for (unsigned inv = 0; inv < 2; inv++) {
        const uint32_t preamble = inv ? NAV_PREAMBLE ^ 0xFFu : NAV_PREAMBLE;
        uint32_t how, next;

        if (word_at(v, p) >> (NAV_WORD_BITS - 8u) != preamble
            || word_at(v, p + NAV_SUBFRAME_BITS) >> (NAV_WORD_BITS - 8u) != preamble)
            continue;
        if (!how_at(v, p, inv, &how) || !how_at(v, p + NAV_SUBFRAME_BITS, inv, &next))
            continue;
        if (how_id(how) < 1 || how_id(how) > 5 || how_count(how) >= NAV_TOW_COUNTS
            || how_count(next) != (how_count(how) + 1u) % NAV_TOW_COUNTS)
            continue;
        if (!v->framed) {
            v->framed = true;
            v->frame_start = p;
            v->frame_count = how_count(how);
            v->frame_inv = inv != 0;
            events |= decode(v, p, v->frame_count, out);
            /* the chain, from the words received since the first of the two headers */
            for (uint64_t b = p; b + NAV_WORD_BITS <= v->nbits; b += NAV_WORD_BITS)
                word(v, b, v->bit0 + (b + NAV_WORD_BITS) * NAV_EPOCHS_PER_BIT - 1u);
        } else {
            const uint64_t index = (p - v->frame_start) / NAV_SUBFRAME_BITS;
            const uint64_t off = (p - v->frame_start) % NAV_SUBFRAME_BITS;

            if (off != 0 || how_count(how) != (v->frame_count + index) % NAV_TOW_COUNTS) {
                if (v->tagged)
                    events |= NAV_EV_TAG_DROPPED;
                v->framed = false;
                v->tagged = false;
                v->inverted = false;
                v->chain = false;
                v->chain_end = -1;
            }
        }
        break;
    }
    return events;
}

/* Add a prompt to the bit under way; the bit's last prompt completes it. */
static uint32_t prompt(struct nav *v, uint64_t n, int32_t p, struct nav_step *out)
{
    unsigned value;

    v->acc += p;
    if ((n - v->bit0) % NAV_EPOCHS_PER_BIT != NAV_EPOCHS_PER_BIT - 1u)
        return 0;
    value = v->acc < 0;
    v->acc = 0;
    return bit(v, value, n, out);
}

/* Close the window that ends with dump `n`. */
static uint32_t window(struct nav *v, uint64_t n, struct nav_step *out)
{
    unsigned peak = 0, named = 0, sum = 0;
    double mean;
    bool clear;

    for (unsigned k = 0; k < NAV_EPOCHS_PER_BIT; k++) {
        sum += v->counts[k];
        if (v->counts[k] > peak) {
            peak = v->counts[k];
            named = k;
        }
        v->counts[k] = 0;
    }
    /* one phase stands out: its count against the mean count of the others */
    mean = (double)(sum - peak) / (double)(NAV_EPOCHS_PER_BIT - 1u);
    clear = peak >= NAV_MIN_EDGES && (double)peak >= NAV_MIN_EDGE_CONTRAST * mean;
    if (v->phase < 0) {
        const uint64_t first = n - (NAV_SYNC_WINDOW - 1u);
        uint32_t events = NAV_EV_PHASE;

        if (!clear)
            return 0;
        v->phase = (int32_t)named;
        v->bit0 = first + named;
        for (unsigned i = named; i < NAV_SYNC_WINDOW; i++)
            events |= prompt(v, first + i, v->kept[i], out);
        return events;
    }
    if (clear && named != (unsigned)v->phase) {
        if (++v->others == NAV_BIT_DROP_WINDOWS) {
            start_over(v, n + 1u);
            return NAV_EV_RESTART;
        }
    } else if (clear) {
        v->others = 0;
    }
    return 0;
}

static uint32_t take(struct nav *v, uint64_t n, int32_t p, struct nav_step *out)
{
    const uint64_t at = n - v->start;
    const int sign = (p > 0) - (p < 0);
    uint32_t events = 0;

    if (sign * v->prev < 0)
        v->counts[at % NAV_EPOCHS_PER_BIT]++;
    v->prev = (int8_t)sign;
    if (v->phase < 0)
        v->kept[at % NAV_SYNC_WINDOW] = p;
    else
        events |= prompt(v, n, p, out);
    if (at % NAV_SYNC_WINDOW == NAV_SYNC_WINDOW - 1u)
        events |= window(v, n, out);
    return events;
}

void nav_dump(struct nav *v, uint64_t n, int32_t prompt_i, struct nav_step *out)
{
    uint32_t events = 0;

    out->has_block = 0;
    if (!v->any || n > v->last) {
        if (n >= v->start) {
            const uint64_t first = !v->any || v->last < v->start ? v->start : v->last + 1u;

            if (n - first > LOOP_GAP_LIMIT) {
                if (v->phase >= 0)
                    events |= NAV_EV_RESTART;
                start_over(v, n);
            } else {
                for (uint64_t lost = first; lost < n; lost++)
                    events |= take(v, lost, 0, out);
            }
            events |= take(v, n, prompt_i, out);
        }
        v->any = true;
        v->last = n;
    }
    out->events = events;
    out->phase = v->phase < 0 ? -1 : (int32_t)(v->bit0 % NAV_EPOCHS_PER_BIT);
    out->tagged = v->tagged;
    out->inverted = v->inverted;
    out->tag_dump = v->tag_dump;
    out->tag_ms = v->tag_ms;
    out->chain_end = v->chain_end;
}
