import unittest
import split, replay

def seg(role, t, words, q="ok"):
    """words: (offset, duration) relative to segment start t."""
    return dict(speaker_role=role, offset_ms=t, duration_ms=max(o + d for o, d in words), human_transcript=q,
                word_offsets_ms=[o for o, _ in words], word_durations_ms=[d for _, d in words])

def call(caller_words, q="what is your zip code"):
    return [seg("agent", 0, [(0, 500)], q), seg("caller", 1000, caller_words), seg("agent", 9000, [(0, 100)])]

def answers(caller_words, **k):
    return replay.parse("s", 1, 2, call(caller_words, **k))[0]

def run(ans, ms):
    return replay.score(ans, replay.replay(ans, lambda question, elapsed: ms))

class Split(unittest.TestCase):
    folds = {"a": 0, "b": 1, "c": -1}
    people = {"a": (0, 3), "b": (1, 2), "c": (0, 1)}
    def test_clean_split_passes(self):
        split.check_isolation(self.folds, self.people, {"a": ["x", "y"], "b": ["z", "w"]})
    def test_copied_recording_across_folds_fails(self):
        with self.assertRaisesRegex(ValueError, "recording"):
            split.check_isolation(self.folds, self.people, {"a": ["x", "y"], "b": ["z", "x"]})
    def test_person_who_is_caller_in_one_fold_and_agent_in_another_fails(self):
        with self.assertRaisesRegex(ValueError, "person"):
            split.check_isolation(self.folds, {**self.people, "b": (1, 0)}, {})
    def test_fixture_is_excluded_and_mixed_calls_are_discarded(self):
        got = split.assign({"x": (0, 3), "y": (0, 1), split.FIXTURE: (0, 3)})
        self.assertEqual(got, {"x": 0, "y": -1})
    def test_test_transcripts_are_locked(self):
        for fold in (2, -1):
            with self.assertRaises(PermissionError):
                replay.load("no-such-folder", fold)

class Replay(unittest.TestCase):
    def test_300ms_pause_survives_a_300ms_timer(self):
        self.assertEqual(run(answers([(0, 100), (400, 100)]), 300)[0].cuts, 0)
    def test_301ms_pause_is_cut_by_a_300ms_timer(self):
        self.assertEqual(run(answers([(0, 100), (401, 100)]), 300)[0].cuts, 1)
    def test_later_pauses_still_count_after_first_interruption(self):
        r = run(answers([(0, 100), (500, 100), (1000, 100)]), 300)[0]
        self.assertEqual((r.holds, r.cuts, r.interrupted), (2, 2, True))
        self.assertEqual(r.first_reply, 1000 + 100 + 300)
    def test_answer_without_pauses_stays_in_delay_denominator(self):
        s = replay.summary(run(answers([(0, 100)]), 300))
        self.assertEqual((s["holds"], s["ends"], s["mean_ms"]), (0, 1, 300))
    def test_no_reply_within_a_second_is_a_miss_charged_1000(self):
        s = replay.summary(run(answers([(0, 100)]), 1200))
        self.assertEqual((s["misses"], s["mean_ms"], s["p95_ms"]), (1, 1000, ">1000"))
    def test_silent_policy_is_a_miss_not_a_win(self):
        a = answers([(0, 100), (500, 100)])
        s = replay.summary(replay.score(a, [[]]))
        self.assertEqual((s["cuts"], s["misses"]), (0, 1))
    def test_reply_during_speech_counts_as_interruption_not_a_cut_pause(self):
        r = replay.score(answers([(0, 100), (500, 100)]), [[1050]])[0]
        self.assertEqual((r.cuts, r.interrupted), (0, True))
    def test_flag_comes_from_the_question(self):
        self.assertTrue(answers([(0, 100)])[0].flagged)
        self.assertFalse(answers([(0, 100)], q="how can i help")[0].flagged)
    def test_policy_sees_question_and_elapsed_time_only(self):
        seen = []
        replay.replay(answers([(0, 100), (500, 100)]), lambda *a: seen.append(a) or 300)
        self.assertEqual(seen, [("what is your zip code", 600), ("what is your zip code", 1100)])
    def test_caller_speaking_again_within_a_second_is_censored(self):
        segs = call([(0, 100)])[:2] + [seg("agent", 1200, [(0, 100)]), seg("caller", 1500, [(0, 100)])]
        self.assertTrue(replay.parse("s", 1, 2, segs)[0][0].censored)
    def test_overlap_is_dropped_and_logged(self):
        segs = call([(0, 100)]); segs[0]["duration_ms"] = 1100
        self.assertEqual(replay.parse("s", 1, 2, segs), ([], {"overlap": 1}))

class Compare(unittest.TestCase):
    def test_savings_are_reference_minus_candidate_in_points(self):
        a = answers([(0, 100), (501, 100)]) * 2
        r = replay.compare(run(a, 300), run(a, 500), draws=20)
        self.assertEqual(r["all"], (100.0, 100.0, 100.0, 0))
        self.assertIsNone(r["ordinary"][0])

if __name__ == "__main__":
    unittest.main()
