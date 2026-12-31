/*
 * The service program under FreeRTOS: three tasks, and a fourth with the observation
 * chain, every object static.
 *
 *   link     (4)  the link's only owner. It opens the session and runs the pass, and
 *                 sleeps until the dump line rises, a request is handed over or the
 *                 service's check period, a tick, has passed.
 *   traffic  (3)  asks the service program for the traffic beside the dumps and hands
 *                 each request to the link task through a queue.
 *   obs      (2)  with SERVICE_OBS: forms the epoch of each latch set the link task hands
 *                 the chain, solves its fix and queues the records for the console.
 *   report   (1)  prints each second's lines and sends the console's text as the port
 *                 takes it.
 *
 * A task is woken for its work through notification entry 0; through entry 1 the link
 * task is woken where a frame ends, on a board whose link waits for an interrupt.
 */
#include "FreeRTOS.h"
#include "queue.h"
#include "task.h"

#include "board.h"
#include "service.h"
#include "service_obs.h"

#ifndef SERVICE_OBS
#define SERVICE_OBS 0
#endif
#define OPTIONS " KERNEL 0x00000001"
#define WORK 0u                 /* the notification entries */
#define MOVED 1u
#define QUEUED 8u               /* requests the queue holds */
#define TRAFFIC_POLL_MS 10u     /* between two looks for traffic at most */
#define CHAIN_REST_TICKS 1000u  /* the longest a run's setup waits for the chain's work */
#define OBS_STACK_WORDS 2048u   /* an epoch and a fix put about 3 KiB of arrays on the stack */

static StaticTask_t link_tcb_, traffic_tcb_, report_tcb_;
static StackType_t link_stack_[1024], traffic_stack_[256], report_stack_[512];
static TaskHandle_t link_task_, traffic_task_, report_task_;
static StaticQueue_t queue_cb_;
static uint8_t queue_store_[QUEUED * sizeof(struct link_request *)];
static QueueHandle_t queue_;
static uint32_t edge_ticks_;
#if SERVICE_OBS
static StaticTask_t obs_tcb_;
static StackType_t obs_stack_[OBS_STACK_WORDS];
static TaskHandle_t obs_task_;
#endif
/* since the task now running was switched in; what the link task ran, and what the three
   tasks ran, since the last second */
static link_ticks since_, link_ran_, busy_ran_;

/* The kernel has stopped: its tick timer is the delay's now. */
static void stop(const char *what, const char *name)
{
    taskDISABLE_INTERRUPTS();
    console_defer(0);
    for (;;) {
        console_puts("KERNEL_FAILED ");
        console_puts(what);
        console_puts(name);
        console_puts("\n");
        led_toggle();
        board_delay_ms(1000);
    }
}

#if SERVICE_OBS
static volatile int chain_at_work_;     /* the chain's task is inside a set's work */
#endif

/* The chain's task can be in the middle of a set's work when a run ends, and the next
   run's setup clears what that work reads: the setup waits for the work's end, a second
   at most. The task runs only while this one is blocked, so a chain found at rest is at
   rest until the setup, which leaves nothing owed. */
static int chain_rests(void)
{
#if SERVICE_OBS
    for (uint32_t ticks = 0; chain_at_work_; ticks++) {
        if (ticks == CHAIN_REST_TICKS) {
            stop("chain", "");
        }
        vTaskDelay(1);
    }
#endif
    return 1;
}

void kernel_assert_failed(void)
{
    stop("assert", "");
}

void vApplicationStackOverflowHook(TaskHandle_t task, char *name)
{
    (void)task;
    stop("stack ", name);
}

/* Called by the kernel where a task is switched out. An interrupt's time goes to the task
   it interrupted: with the DMA mover the link task sleeps over a frame, and the interrupts
   that end the frame fall on the task that runs meanwhile, most often the idle task. That
   time is in neither share. */
void kernel_switched_out(void *task)
{
    const link_ticks t = board_now();
    const link_ticks ran = t - since_;

    since_ = t;
    if (task == link_task_) {
        link_ran_ += ran;
    }
    if (task == link_task_ || task == traffic_task_ || task == report_task_) {
        busy_ran_ += ran;
    }
#if SERVICE_OBS
    if (task == obs_task_) {
        busy_ran_ += ran;
    }
#endif
}

/* From the link task, where the run's seconds begin: what ran before, the session's open
   and the setup, is no part of the first second. */
static void shares_begin(void)
{
    taskENTER_CRITICAL();
    since_ = board_now();
    link_ran_ = busy_ran_ = 0;
    taskEXIT_CRITICAL();
}

/* The second's shares, from the link task. */
static void shares(void)
{
    link_ticks ran, link, busy;

    taskENTER_CRITICAL();
    ran = board_now() - since_;
    since_ += ran;
    link = link_ran_ + ran;
    busy = busy_ran_ + ran;
    link_ran_ = busy_ran_ = 0;
    taskEXIT_CRITICAL();
    service_shares(link, busy);
}

static void rise_from_isr(void)
{
    BaseType_t woken = pdFALSE;

    vTaskNotifyGiveIndexedFromISR(link_task_, WORK, &woken);
    portYIELD_FROM_ISR(woken);
}

/* The link's wait for a frame's end, in the link task: the bound in whole ticks, and one
   more for the tick under way. */
static void moved_wait(link_ticks timeout)
{
    (void)ulTaskNotifyTakeIndexed(MOVED, pdTRUE, pdMS_TO_TICKS(timeout / board_transport.ticks_per_ms + 1u) + 1u);
}

static void moved_from_isr(void)
{
    BaseType_t woken = pdFALSE;

    vTaskNotifyGiveIndexedFromISR(link_task_, MOVED, &woken);
    portYIELD_FROM_ISR(woken);
}

/* the pass's two calls for the traffic, in the link task */
static struct link_request *take(void)
{
    struct link_request *r = 0;

    (void)xQueueReceive(queue_, &r, 0);
    return r;
}

static void done(void)
{
    (void)xTaskNotifyGiveIndexed(traffic_task_, WORK);
}

static void link_fn(void *arg)
{
    (void)arg;
    service_traffic_from(take, done);
    board_irq_notify(rise_from_isr);
    board_link_wait(moved_wait, moved_from_isr);
    for (;;) {
        struct link_session session;
        int status, timed;

        /* This task prints the lines before a run's first second, the report task the
           seconds': a run begins only once the last one's seconds are printed, however
           far behind the console is. */
        while (service_reporting()) {
            vTaskDelay(1);
        }
        board_options(SERVICE_PROGRAM, OPTIONS);
        status = link_open(&session);
        if (status != LINK_OK) {
            console_puts("OPEN_FAILED ");
            console_hex((uint32_t)status);
            console_puts("\n");
        } else if (chain_rests()
                   && service_setup(&session, board_irq_level, board_irq_capture, edge_ticks_) == 0) {
            (void)xTaskNotifyGiveIndexed(report_task_, WORK);
            timed = 0;
            while (!service_done() && status != LINK_SESSION_OVER) {
                /* A line that is high over a pass that found nothing to do is stuck, or
                   a slot's that is not served: the tasks below get their tick all the
                   same. A dump that landed since has given the notification. */
                if (!board_irq_level() || service_idle()) {
                    (void)ulTaskNotifyTakeIndexed(WORK, pdTRUE, 1);
                }
                status = service_pass();
                if (status == LINK_BUSY) {
                    /* The pass gave up with dumps pending, the line stays high and the
                       next pass would follow at once: a run that asks more than the
                       processor has would give the tasks below nothing, and print
                       nothing. Their tick costs it the dumps of a millisecond, which
                       are counted. */
                    vTaskDelay(1);
                }
#if SERVICE_OBS
                if (obsx_waiting()) {
                    (void)xTaskNotifyGiveIndexed(obs_task_, WORK);
                }
#endif
                if (!timed && service_running()) {
                    timed = 1;
                    shares_begin();
                }
                if (service_second()) {
                    shares();
                    (void)xTaskNotifyGiveIndexed(report_task_, WORK);
                }
            }
            /* the traffic task waits for the request the pass holds, and the next run's
               setup would forget it */
            link_service_stop();
            if (status == LINK_SESSION_OVER) {
                /* the run has no END: its line, after the second that is being printed */
                while (service_reporting()) {
                    vTaskDelay(1);
                }
                console_puts("SESSION_OVER ");
                console_hex(session.number);
                console_puts("\n");
            }
        }
        (void)xTaskNotifyGiveIndexed(report_task_, WORK);   /* this task's own lines */
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

static void traffic_fn(void *arg)
{
    (void)arg;
    for (;;) {
        struct link_request *r = service_traffic_next();

        if (!r) {
            /* to the tick after the next set's due time (a tick is a millisecond), and
               one tick when it has just come */
            const uint32_t ms = service_traffic_wait_ms(TRAFFIC_POLL_MS);

            vTaskDelay(pdMS_TO_TICKS(ms ? ms : 1u));
            continue;
        }
        (void)xQueueSend(queue_, &r, portMAX_DELAY);
        (void)xTaskNotifyGiveIndexed(link_task_, WORK);
        (void)ulTaskNotifyTakeIndexed(WORK, pdTRUE, portMAX_DELAY);     /* until it is done */
    }
}

#if SERVICE_OBS
static void obs_fn(void *arg)
{
    (void)arg;
    for (;;) {
        (void)ulTaskNotifyTakeIndexed(WORK, pdTRUE, portMAX_DELAY);
        chain_at_work_ = 1;
        while (obsx_work()) {
        }
        chain_at_work_ = 0;
    }
}
#endif

static void report_fn(void *arg)
{
    (void)arg;
    for (;;) {
        /* The port takes sixteen characters at once and at 115200 baud sends eleven in a
           tick: while text is left, a tick's sleep; else until there are lines. A
           faster console is fed the same way, sixteen characters a tick. */
        (void)ulTaskNotifyTakeIndexed(WORK, pdTRUE, console_drain() ? 1 : portMAX_DELAY);
        if (service_reporting()) {
            /* the link's, the traffic's, the chain's and this task's */
            const uint32_t free_words[SERVICE_STACKS] = {
                uxTaskGetStackHighWaterMark(link_task_), uxTaskGetStackHighWaterMark(traffic_task_),
#if SERVICE_OBS
                uxTaskGetStackHighWaterMark(obs_task_),
#else
                0u,
#endif
                uxTaskGetStackHighWaterMark(0)};

            service_stacks(free_words);
        }
        service_print();
    }
}

int main(void)
{
    board_init();
    link_init(&board_transport, board_frame(), LINK_QUAD, &LINK_CONFIG_DEFAULT);
    board_banner(SERVICE_PROGRAM, OPTIONS);
    edge_ticks_ = board_event_edges();
    console_defer(1);

    queue_ = xQueueCreateStatic(QUEUED, sizeof(struct link_request *), queue_store_, &queue_cb_);
    link_task_ = xTaskCreateStatic(link_fn, "link", 1024, 0, 4, link_stack_, &link_tcb_);
    traffic_task_ = xTaskCreateStatic(traffic_fn, "traffic", 256, 0, 3, traffic_stack_, &traffic_tcb_);
#if SERVICE_OBS
    obs_task_ = xTaskCreateStatic(obs_fn, "obs", OBS_STACK_WORDS, 0, 2, obs_stack_, &obs_tcb_);
#endif
    report_task_ = xTaskCreateStatic(report_fn, "report", 512, 0, 1, report_stack_, &report_tcb_);
    vTaskStartScheduler();
    for (;;) {
    }
}
