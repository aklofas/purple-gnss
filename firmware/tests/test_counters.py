"""The link's two counter words."""



from linklib import Link, Script


def test_the_two_words_are_read_at_their_addresses():
    link = Link(Script().reply([0x02010003]).reply([7]), quad=True)
    assert link.lib.link_status() == 0x02010003
    assert link.lib.link_status2() == 7
    assert [(f.cmd, f.addr, f.n) for f in link.frames] == [(0x21, 0x000F, 1), (0x21, 0x0016, 1)]
