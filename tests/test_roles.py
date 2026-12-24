import json
import warnings

import pytest

from tablescribe import roles
from tablescribe.config import TableConfig
from tablescribe.models import Segment
from tablescribe.roles import assign_roles, build_prompt

CFG = TableConfig(kind="game", host="Dana", players={"Robin": "Thistle", "Sam": "Brom"},
                  glossary=["Grimsby", "Thistle"])


def seg(i, text, person="Dana", **kw):
    return Segment(id=i, start=float(i), end=i + 0.9, text=text, cluster="c0",
                   person=person, **kw)


class Runner:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return r if isinstance(r, str) else json.dumps(r)


def test_roles_applied_from_valid_reply():
    segs = [seg(0, "The door creaks open."), seg(1, "I look inside.", "Robin")]
    r = Runner([{"id": 0, "role": "narration", "text": "The door creaks open."},
                {"id": 1, "role": "pc:Thistle", "text": "I look inside."}])
    out = assign_roles(segs, CFG, r)
    assert [s.role for s in out] == ["narration", "pc:Thistle"]
    assert all("unclear-role" not in s.flags for s in out)
    assert [s.person for s in out] == ["Dana", "Robin"]


def test_player_cannot_be_given_npc_role():
    segs = [seg(0, "Hello there.", "Robin")]
    out = assign_roles(segs, CFG, Runner([{"id": 0, "role": "npc:Grimsby", "text": "Hello there."}]))
    assert out[0].role is None and "unclear-role" in out[0].flags


def test_player_cannot_be_another_players_pc():
    segs = [seg(0, "Hello there.", "Robin")]
    out = assign_roles(segs, CFG, Runner([{"id": 0, "role": "pc:Brom", "text": "Hello there."}]))
    assert out[0].role is None and "unclear-role" in out[0].flags


def test_malformed_reply_keeps_text():
    segs = [seg(0, "One."), seg(1, "Two.", "Robin")]
    r = Runner("sorry")
    out = assign_roles(segs, CFG, r)
    assert [s.text for s in out] == ["One.", "Two."]
    assert all(s.role is None and "unclear-role" in s.flags for s in out)
    assert len(r.prompts) == 2  # retried once


def test_malformed_then_valid_retry_works():
    segs = [seg(0, "One.")]
    r = Runner("sorry", [{"id": 0, "role": "narration", "text": "One."}])
    assert assign_roles(segs, CFG, r)[0].role == "narration"


def test_malformed_keeps_previous_role():
    segs = [seg(0, "One.", role="narration")]
    out = assign_roles(segs, CFG, Runner("nope"))
    assert out[0].role == "narration" and "unclear-role" in out[0].flags


def test_dropped_line_flagged_others_applied():
    segs = [seg(0, "One."), seg(1, "Two.")]
    out = assign_roles(segs, CFG, Runner([{"id": 0, "role": "narration", "text": "One."}]))
    assert out[0].role == "narration"
    assert out[1].role is None and "unclear-role" in out[1].flags


def test_wording_change_rejected():
    segs = [seg(0, "The goblin runs away.")]
    out = assign_roles(segs, CFG, Runner([{"id": 0, "role": "narration", "text": "A goblin flees."}]))
    assert out[0].text == "The goblin runs away."
    assert "unclear-role" in out[0].flags and out[0].role is None


def test_glossary_fix_accepted():
    segs = [seg(0, "Grimsbee bows low.")]
    out = assign_roles(segs, CFG, Runner([{"id": 0, "role": "narration", "text": "Grimsby bows low."}]))
    assert out[0].text == "Grimsby bows low." and out[0].role == "narration"


def test_non_glossary_substitution_rejected():
    segs = [seg(0, "Grimsbee bows low.")]
    out = assign_roles(segs, CFG, Runner([{"id": 0, "role": "narration", "text": "Wizard bows low."}]))
    assert out[0].text == "Grimsbee bows low."


def test_unknown_person_lines_sent_as_unknown():
    segs = [seg(0, "Who goes there?", person=None)]
    r = Runner([{"id": 0, "role": "npc:Grimsby", "text": "Who goes there?"}])
    out = assign_roles(segs, CFG, r)
    assert "0 | unknown | Who goes there?" in r.prompts[0]
    assert out[0].role is None and "unclear-role" in out[0].flags
    r2 = Runner([{"id": 0, "role": "unclear", "text": "Who goes there?"}])
    out2 = assign_roles(segs, CFG, r2)
    assert out2[0].role is None and out2[0].text == "Who goes there?"


def test_dm_can_be_npc_but_not_pc():
    segs = [seg(0, "Greetings."), seg(1, "Hm.")]
    out = assign_roles(segs, CFG, Runner([{"id": 0, "role": "npc:Grimsby", "text": "Greetings."},
                                          {"id": 1, "role": "pc:Thistle", "text": "Hm."}]))
    assert out[0].role == "npc:Grimsby"
    assert out[1].role is None and "unclear-role" in out[1].flags


def test_confirmed_untouched_and_person_never_changed():
    segs = [seg(0, "Keep me.", role="ooc", confirmed=True), seg(1, "Next.")]
    r = Runner([{"id": 0, "role": "narration", "text": "Changed."},
                {"id": 1, "role": "narration", "text": "Next."}])
    out = assign_roles(segs, CFG, r)
    assert out[0].role == "ooc" and out[0].text == "Keep me." and out[0].confirmed
    assert out[1].role == "narration"


def test_stale_unclear_flag_cleared_on_success():
    segs = [seg(0, "One.", flags=["unclear-role", "crosstalk"])]
    out = assign_roles(segs, CFG, Runner([{"id": 0, "role": "narration", "text": "One."}]))
    assert out[0].flags == ["crosstalk"]


def test_input_not_mutated():
    segs = [seg(0, "One.")]
    assign_roles(segs, CFG, Runner("bad"))
    assert segs[0].flags == [] and segs[0].role is None


def test_reply_in_code_fence():
    segs = [seg(0, "One.")]
    body = '```json\n[{"id": 0, "role": "ooc", "text": "One."}]\n```'
    assert assign_roles(segs, CFG, Runner(body))[0].role == "ooc"


def test_batches_with_context_overlap():
    segs = [seg(i, f"Line {i}.") for i in range(25)]
    seen = []

    def runner(prompt):
        ids = [int(l.split(" | ")[0]) for l in prompt.split("LINES:\n")[1].splitlines() if " | " in l]
        seen.append(ids)
        return json.dumps([{"id": i, "role": "narration", "text": f"Line {i}."} for i in ids])

    out = assign_roles(segs, CFG, runner, batch_size=10)
    assert len(seen) == 3 and seen[0] == list(range(10)) and seen[1] == list(range(10, 20))
    assert all(s.role == "narration" for s in out)


def test_prompt_contents():
    p = build_prompt([seg(0, "Hi.")], CFG)
    assert "Dana" in p and "Thistle" in p and "Grimsby" in p
    assert "never" in p.lower()


def test_prompt_counts_player_actions_as_their_character():
    # "I grab him and spin him around" is the character acting, not table talk;
    # the summary drops ooc lines, so these must come back as pc.
    p = build_prompt([seg(0, "I grab him.", "Robin")], CFG)
    rules = p.split("LINES:")[0]
    assert "what their character does" in rules
    assert "dice" in rules and "rules" in rules  # what stays ooc is spelled out


def test_prompt_explains_unannounced_npc_voices():
    # The DM slips into an NPC's voice without saying so ("I think he took the
    # ledger you were looking for"); that is npc, named from context.
    p = build_prompt([seg(0, "I don't know anything!")], CFG)
    rules = p.split("LINES:")[0]
    assert "without announcing" in rules
    assert "first person" in rules
    assert "npc:<Name>" in rules and "from context" in rules


def test_unnamed_npc_role_accepted():
    out = assign_roles([seg(0, "Halt!")], CFG,
                       Runner([{"id": 0, "role": "npc:guard", "text": "Halt!"}]))
    assert out[0].role == "npc:guard"


def test_no_claude_skips_roles(monkeypatch):
    monkeypatch.setattr(roles, "claude_available", lambda: False)
    segs = [seg(0, "One.")]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = assign_roles(segs, CFG, None)
    assert len(w) == 1 and out[0].role is None and out[0].text == "One."


def test_runner_uses_stdin_and_parses_result(monkeypatch):
    captured = {}

    class P:
        returncode = 0
        stdout = json.dumps({"result": "[]"})
        stderr = ""

    def fake_run(cmd, **kw):
        captured.update(cmd=cmd, **kw)
        return P()

    monkeypatch.setattr(roles.subprocess, "run", fake_run)
    monkeypatch.setattr(roles.shutil, "which", lambda n: "claude")
    assert roles.ClaudeCodeRunner(model="m")("PROMPT") == "[]"
    assert captured["input"] == "PROMPT" and "PROMPT" not in captured["cmd"]
    assert "--model" in captured["cmd"]
    cmd = captured["cmd"]
    assert cmd[cmd.index("--tools") + 1] == ""
    for f in ("--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands"):
        assert f in cmd
    import os
    assert captured["cwd"] != os.getcwd() and "tablescribe-roles-" in str(captured["cwd"])


def test_runner_nonzero_exit_raises(monkeypatch):
    class P:
        returncode = 1
        stdout = ""
        stderr = "boom"

    monkeypatch.setattr(roles.subprocess, "run", lambda *a, **k: P())
    monkeypatch.setattr(roles.shutil, "which", lambda n: "claude")
    with pytest.raises(RuntimeError):
        roles.ClaudeCodeRunner()("x")


def test_runner_exception_does_not_crash_pass():
    def boom(prompt):
        raise RuntimeError("cli down")

    out = assign_roles([seg(0, "One.")], CFG, boom)
    assert out[0].role is None and "unclear-role" in out[0].flags


def test_envelope_is_error_raises_with_cause():
    with pytest.raises(RuntimeError, match="rate limited"):
        roles._unwrap_envelope(json.dumps({"is_error": True, "result": "rate limited"}))


@pytest.mark.parametrize("bad", ["not json", "[1]", json.dumps({"x": 1}),
                                 json.dumps({"result": 5})])
def test_envelope_bad_shapes_raise(bad):
    with pytest.raises(RuntimeError):
        roles._unwrap_envelope(bad)


def test_envelope_with_fenced_reply():
    inner = '```json\n[{"id": 0, "role": "ooc", "text": "One."}]\n```'
    env = json.dumps({"result": inner})
    assert assign_roles([seg(0, "One.")], CFG, lambda p: roles._unwrap_envelope(env))[0].role == "ooc"


def test_empty_array_for_nonempty_batch_is_unusable():
    r = Runner("[]")
    out = assign_roles([seg(0, "One.")], CFG, r)
    assert "unclear-role" in out[0].flags and len(r.prompts) == 2


def test_circuit_breaker_stops_after_three_failed_batches():
    segs = [seg(i, f"L{i}.") for i in range(10)]
    r = Runner("garbage")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = assign_roles(segs, CFG, r, batch_size=2)
    assert len(r.prompts) == 6  # 3 batches x (call + retry), then no more calls
    assert all("unclear-role" in s.flags for s in out)
    assert sum("consecutive" in str(x.message) for x in w) == 1


def test_circuit_breaker_resets_on_success():
    segs = [seg(i, f"L{i}.") for i in range(6)]
    calls = {"n": 0}

    def runner(prompt):
        calls["n"] += 1
        ids = [int(l.split(" | ")[0]) for l in prompt.split("LINES:\n")[1].splitlines() if " | " in l]
        if ids[0] in (2,):
            return "bad"
        return json.dumps([{"id": i, "role": "narration", "text": f"L{i}."} for i in ids])

    out = assign_roles(segs, CFG, runner, batch_size=2)
    assert out[0].role == "narration" and out[4].role == "narration"


def test_on_batch_called_after_each_batch():
    segs = [seg(i, f"L{i}.") for i in range(4)]
    snaps = []
    r = Runner([{"id": i, "role": "narration", "text": f"L{i}."} for i in range(4)])
    assign_roles(segs, CFG, r, batch_size=2,
                 on_batch=lambda cur: snaps.append([s.role for s in cur]))
    assert snaps == [["narration", "narration", None, None],
                     ["narration"] * 4]


# ---- I3: confirmed lines without a role get one; context from the full list ----

def test_confirmed_line_without_role_gets_role_but_keeps_text():
    segs = [seg(0, "Robin's line.", person="Robin", confirmed=True)]
    r = Runner([{"id": 0, "role": "pc:Thistle", "text": "Grimsby's line."}])
    out = assign_roles(segs, CFG, r)
    assert out[0].role == "pc:Thistle" and out[0].text == "Robin's line."
    assert out[0].person == "Robin" and out[0].confirmed


def test_context_comes_from_full_segment_list():
    full = [seg(0, "Earlier narration.", role="narration"), seg(1, "Earlier talk.", role="ooc"),
            seg(2, "Pending.")]
    r = Runner([{"id": 2, "role": "ooc", "text": "Pending."}])
    assign_roles([full[2]], CFG, r, context_source=full)
    ctx = r.prompts[0].split("CONTEXT")[1].split("LINES:")[0]
    assert "Earlier narration." in ctx and "Earlier talk." in ctx


# ---- I7: a glossary swap must look like a misspelling of that name ----

def test_swap_of_unrelated_word_for_glossary_name_rejected():
    segs = [seg(0, "the goblin bows.")]
    out = assign_roles(segs, CFG, Runner([{"id": 0, "role": "narration",
                                           "text": "Grimsby goblin bows."}]))
    assert out[0].text == "the goblin bows." and "unclear-role" in out[0].flags


def test_close_misspelling_swap_accepted():
    from tablescribe.roles import _text_ok
    assert _text_ok("Grimsbee waves.", "Grimsby waves.", CFG)
    assert _text_ok("Thistel waves.", "Thistle waves.", CFG)
    assert not _text_ok("the waves.", "Grimsby waves.", CFG)


# ---- minor: role values are stripped; "npc:" needs a name ----

@pytest.mark.parametrize("bad", ["npc:", "npc:   ", " npc: "])
def test_npc_without_name_rejected(bad):
    out = assign_roles([seg(0, "Hello.")], CFG, Runner([{"id": 0, "role": bad, "text": "Hello."}]))
    assert out[0].role is None and "unclear-role" in out[0].flags


def test_role_whitespace_is_stripped():
    out = assign_roles([seg(0, "Hello.")], CFG,
                       Runner([{"id": 0, "role": " npc:Grimsby ", "text": "Hello."}]))
    assert out[0].role == "npc:Grimsby"
    out = assign_roles([seg(0, "Hi.", person="Robin")], CFG,
                       Runner([{"id": 0, "role": "pc:Thistle\n", "text": "Hi."}]))
    assert out[0].role == "pc:Thistle"
