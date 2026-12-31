"""The navigation data a running receiver keeps: for each satellite one data set in use and
one being assembled, the ionosphere parameters, and the week the satellites name.

A data set is the clock and orbit parameters of subframes 1 to 3. The rules, which are
stated here (the rules page, `docs/receiver-rules.md`, has no section on the data sets):

- The last subframes 1, 2 and 3 of a satellite make a set whenever their issue numbers
  agree, as `pyrx.lnav.assemble_ephemerides_with_tow` makes one from a whole track.
- The newest set of a satellite replaces the one before, which is gone: a satellite that
  begins to send a new set has made the old one obsolete, whatever the new one says. A set
  from outside (a warm start) is the current one until the satellite's own replaces it.
- A set is used when it says healthy with an accuracy index of 9 or less
  (`pyrx.orbits.usable`) and only inside its fit interval: four hours about its reference
  time with the fit flag clear, longer by IS-GPS-200's table 20-XII with the flag set. A
  set that may not be used is kept all the same, so the satellite is left out. Healthy is
  a health code of zero: any other refuses the satellite, also one that concerns only
  signals the receiver does not use. The alert flag of a subframe's handover word is not
  read, and an alerted satellite's data is used, as `pyrx`, RTKLIB and Pocket SDR use it
  (IS-GPS-200 leaves both to the user).
- The week is the one the subframes 1 name, the 10-bit number counted on from the first
  one's era, so the weeks go on past number 1023. Satellites that name different weeks are
  settled as channels that name different times are (`pyrx.observables.agreement`).
"""

from dataclasses import dataclass

from pyrx._obstime import agreement
from pyrx.ephemeris import Ephemeris, Ionosphere
from pyrx.gpstime import WEEK_S, full_week
from pyrx.lnav import IONO_PAGE_SV_ID, decode_subframe
from pyrx.orbits import usable
from pyrx.signalspec import SIGNALS

from fpgamodel.nav import Block

EVT_DATA_SET = 8  # a new data set became a satellite's current one (the receiver's events)
_PRNS = {"G": SIGNALS["L1CA"].prns, "E": SIGNALS["E1"].prns}  # the satellites with a place
WEEKS_10_BIT = 1024


@dataclass(frozen=True)
class DataSet:
    """A satellite's data set, `tow1` the time of the week at which the subframe 1 it was
    last made from began and `week` the week of that time; until the satellite's next
    subframe 1, a set completed after a set from outside was loaded carries that one's
    two."""

    eph: Ephemeris
    tow1: int
    week: int


def fit_half(eph: Ephemeris) -> int:
    """Half the curve fit interval of a GPS data set in s, from its fit flag and its issue
    of data, clock (IS-GPS-200N, table 20-XII)."""
    if eph.fit == 0:
        return 2 * 3600
    if 240 <= eph.iodc <= 247:
        return 4 * 3600
    if 248 <= eph.iodc <= 255 or eph.iodc == 496:
        return 7 * 3600
    if 497 <= eph.iodc <= 503 or 1021 <= eph.iodc <= 1023:
        return 13 * 3600
    return 3 * 3600


def _weeks_on(dt: float) -> int:
    """The weeks from one time to another that are less than half a week apart, `dt` being
    the second's time of the week less the first's."""
    return int(dt < -WEEK_S / 2) - int(dt >= WEEK_S / 2)


class Store:
    """The data sets of the satellites, keyed by system letter and PRN."""

    def __init__(self):
        self.current: dict[tuple[str, int], DataSet] = {}
        self.assembly: dict[tuple[str, int], dict] = {}  # the last subframes 1, 2 and 3
        # the week and the time of the week of each satellite's last subframe 1
        self.named: dict[tuple[str, int], tuple[int, int]] = {}
        self.last_week: int | None = None  # the week named last, which dates the next
        self.ionosphere: Ionosphere | None = None

    def block(self, b: Block) -> int:
        """Take a decoded block; `EVT_DATA_SET` when it completes a set that differs from
        the satellite's current one, else 0: a repeat takes the current one's place
        without an event."""
        sf = decode_subframe(b.bits, b.d29, b.d30, b.prn)
        f = sf.fields
        if sf.sf_id == 4 and f.get("page_sv_id") == IONO_PAGE_SV_ID:
            alpha = tuple(f[f"alpha{i}"] for i in range(4))
            beta = tuple(f[f"beta{i}"] for i in range(4))
            self.ionosphere = Ionosphere(alpha, beta)
        if sf.sf_id > 3 or b.prn not in _PRNS["G"]:
            return 0
        key = ("G", b.prn)
        latest = self.assembly.setdefault(key, {})
        latest[sf.sf_id] = sf
        if sf.sf_id == 1:
            self.named[key] = (self._week(f["wn"]), sf.tow_s)
        if len(latest) < 3:
            return 0
        sf1, sf2, sf3 = latest[1], latest[2], latest[3]
        iode = sf2.fields["iode"]
        if iode != sf3.fields["iode"] or iode != sf1.fields["iodc"] & 0xFF:
            return 0
        eph = Ephemeris(
            prn=b.prn,
            **sf1.fields,
            **sf2.fields,
            **{k: v for k, v in sf3.fields.items() if k != "iode"},
        )
        before = self.current.get(key)
        self.current[key] = DataSet(eph, *reversed(self.named[key]))
        return 0 if before is not None and before.eph == eph else EVT_DATA_SET

    def load(self, ds: DataSet) -> None:
        """Take a set from outside as its satellite's current one. ValueError for a
        satellite that is none of GPS's or Galileo's."""
        key = (ds.eph.system, ds.eph.prn)
        if ds.eph.prn not in _PRNS.get(ds.eph.system, ()):
            raise ValueError(f"no satellite {ds.eph.system}{ds.eph.prn:02d}")
        self.current[key] = ds
        self.named[key] = (ds.week, ds.tow1)
        self.last_week = ds.week

    def usable(self, system: str, prn: int, week: int, tow: float) -> Ephemeris | None:
        """The satellite's set for the time `tow` of the week `week`, None when it has
        none or its set may not be used then."""
        ds = self.current.get((system, prn))
        if ds is None or not usable(ds.eph):
            return None
        toe_week = ds.week + _weeks_on(ds.eph.toe - ds.tow1)
        dt = (week - toe_week) * WEEK_S + (tow - ds.eph.toe)
        return ds.eph if abs(dt) <= fit_half(ds.eph) else None

    def weeks(self, tow: float) -> dict[tuple[str, int], int]:
        """The week of the time `tow` of the week, as each satellite with a subframe 1
        names it. `tow` is less than half a week from that subframe."""
        return {key: week + _weeks_on(tow - tow1) for key, (week, tow1) in self.named.items()}

    def week(self, tow: float) -> int | None:
        """The week of the time `tow` of the week, None while no subframe 1 has named one
        or while the satellites contradict each other on it."""
        named = list(self.weeks(tow).values())
        keep = agreement(named, 0) if named else None
        if keep is None or not keep.any():
            return None
        return named[int(keep.argmax())]

    def iono(self) -> Ionosphere | None:
        """The ionosphere parameters of subframe 4 page 18, None until one has come."""
        return self.ionosphere

    def _week(self, wn: int) -> int:
        """The week a 10-bit week number names: in the era of `pyrx.gpstime.full_week` for
        the first, and for every later one the week of that number nearest the last."""
        week = full_week(wn)
        if self.last_week is not None:
            half = WEEKS_10_BIT // 2
            week = self.last_week + (week - self.last_week + half) % WEEKS_10_BIT - half
        self.last_week = week
        return week
