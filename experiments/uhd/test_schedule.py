"""CPU tests for --schedule. check_midrun.py runs it through real sd-scripts datasets."""
from collections import Counter
from itertools import groupby
import random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import train
from rs_moss.schedule import Plan, cycle, expand, halves, parse

FILES = [x for key in ("dit", "text-encoder", "vae", "dataset", "output") for x in ("--" + key, "x")]


class ScheduleTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse("2560:3, 3072"), [(2560, 3), (3072, 1)])
        same = [(2560, 3), (3072, 1)]
        for text in ("2560:75%,3072:25%", "2560:0.75,3072:0.25", "2560:6,3072:2", "2560:1.5,3072:0.5"):
            self.assertEqual(parse(text), same)
        self.assertEqual(parse("1024:20%, 2560:50%, 3072:30%"), [(1024, 2), (2560, 5), (3072, 3)])
        self.assertEqual(parse("2560:67%,3072:33%"), [(2560, 67), (3072, 33)])
        for bad in ("2560:75%,3072:20%", "2560:75%,3072:25", "2560:75%,3072", "2560:0.33333,3072:1", "2560:%",
                    "", "2560:0", "2561", "128", "3072:1,3072:2", "2560x:1", "2560:1e2", "2560:0.0", "3072:-1"):
            with self.subTest(bad), self.assertRaises(ValueError):
                parse(bad)
            with self.subTest(bad), self.assertRaises(SystemExit), patch("sys.stderr"):
                if not bad:
                    raise SystemExit
                train.options([*FILES, "--mode", "stock", "--schedule", bad])

    def test_cycle_is_spread_out(self):
        self.assertEqual(Counter(cycle(parse("1024:5,2560:4,3072:1"))), {0: 5, 1: 4, 2: 1})
        slots = cycle(parse("2560:3,3072:1"))
        self.assertEqual(sorted(slots), [0, 0, 0, 1])
        slots = cycle(parse("2560:4,3072:2")) * 2
        self.assertEqual({b - a for a, b in zip(*[[i for i, s in enumerate(slots) if s][k:] for k in (0, 1)])}, {3})

    def test_expand(self):
        spec = {"general": {"enable_bucket": True, "max_bucket_reso": 2048},
                "datasets": [{"resolution": 1, "subsets": [{"image_dir": "x"}]}]}
        out = expand(spec, parse("2560:3,3072:1"))
        self.assertEqual([(d["resolution"], d["max_bucket_reso"]) for d in out["datasets"]], [(2560, 2560), (3072, 3072)])
        self.assertEqual(spec["datasets"][0]["subsets"], [{"image_dir": "x"}])
        with self.assertRaises(ValueError):
            expand({"datasets": spec["datasets"]}, parse("3072"))

    def plan(self, text, epochs, images=1000):
        entries = parse(text)
        datasets = [SimpleNamespace(
            image_data={str(i): SimpleNamespace(absolute_path=f"/d/{i}", image_size=(10, 10)) for i in range(images)},
            buckets_indices=[SimpleNamespace(bucket_index=0, batch_index=i) for i in range(images)],
            bucket_manager=SimpleNamespace(buckets=[[str(i) for i in range(images)]]), current_epoch=0,
        ) for _ in entries]
        sizes = [images * (i + 1) for i in range(len(entries))]
        plan = Plan(text, epochs, 42)
        with patch("builtins.print"):
            plan.bind(SimpleNamespace(datasets=datasets, cumulative_sizes=sizes))
        return plan, datasets

    def test_every_image_gets_its_share(self):
        plan, datasets = self.plan("1024:5,2560:4,3072:1", 10)
        for epoch in range(3):
            self.assertEqual(Counter(plan.entry(epoch, i) for i in range(1000)), {0: 500, 1: 400, 2: 100})
        for i in range(1000):
            self.assertEqual(Counter(plan.entry(e, i) for e in range(10)), {0: 5, 1: 4, 2: 1})
        self.assertEqual([len(d.image_data) for d in datasets], [1000, 1000, 1000])

    def test_phases(self):
        plan, _ = self.plan("2560:3,3072:1", 4)
        order = list(range(1000))
        random.Random(0).shuffle(order)
        last = []
        for epoch in range(4):
            got = plan.phases(epoch, order)
            self.assertEqual([plan.entry(epoch, i) for i in got], [0] * 750 + [1] * 250)
            for part in (got[:750], got[750:]):
                self.assertEqual(part, [i for i in order if i in set(part)])
            last += got[750:]
        self.assertEqual(sorted(last), list(range(1000)))

    def test_rounds(self):
        plan, _ = self.plan("2560:3,3072:1", 2)
        self.assertNotIn("round", plan.text)
        order = list(range(1000))
        random.Random(0).shuffle(order)
        for epoch in range(2):
            plan.rounds = 1
            once = plan.phases(epoch, order)
            plan.rounds = 4
            got = plan.phases(epoch, order)
            self.assertEqual(sorted(got), sorted(once))
            sizes = [plan.entry(epoch, i) for i in got]
            parts = [(k, len(list(g))) for k, g in groupby(sizes)]
            self.assertEqual([k for k, _ in parts], [0, 1] * 4)
            self.assertTrue(all(n in ((187, 188), (62, 63))[k] for k, n in parts))
            self.assertEqual([a[1] + b[1] for a, b in zip(parts[::2], parts[1::2])], [250] * 4)
            self.assertEqual(sizes.count(1), 250)
            self.assertEqual(sizes[-1], 1)
            for e in (0, 1):
                self.assertEqual([i for i in got if plan.entry(epoch, i) == e], [i for i in once if plan.entry(epoch, i) == e])
        plan.rounds = 5000  # More rounds than images.
        self.assertEqual(sorted(plan.phases(0, order)), sorted(order))
        self.assertIn("in 4 even rounds", Plan("2560:3,3072:1", 1, 42, rounds=4).text)

    def by_size(self, images, text="2560:3,3072:1", epochs=4, group=r"^(\w+?)_", rounds=1):
        plan = Plan(text, epochs, 42, "size", group, rounds)
        plan.arrange(images)
        return plan

    def test_largest_of_each_skin(self):
        # 100 skins: 4 standing < 2 cut scenes < 2 interactions.
        images = {f"/d/skin{s}_{kind}{k}.png": (1, size) for s in range(100) for kind, size, n in (
            ("stand", (1500, 2500), 4), ("cut", (3840, 2160), 2), ("inter", (4000, 4000), 2)) for k in range(n)}
        plan = self.by_size(images)
        for epoch in range(4):
            top = [plan.items[i][0] for i in range(800) if plan.entry(epoch, i)]
            self.assertEqual(sorted(top), sorted(p for p in images if "inter" in p))
        self.assertEqual(len(plan.used(0)), 600)
        self.assertEqual(sorted(p for p, _ in plan.items), sorted(images))

    def test_small_skins_take_turns(self):
        # 3 images hold 0.75 of a slot: three epochs of four, always the largest.
        images = {f"/d/skin{s}_{k}.png": (1, (1000 + k, 1000)) for s in range(40) for k in range(3)}
        plan = self.by_size(images)
        top = [[plan.items[i][0] for i in range(120) if plan.entry(e, i)] for e in range(4)]
        self.assertEqual([len(t) for t in top], [30] * 4)
        self.assertEqual(set(Counter(sum(top, [])).values()), {3})
        self.assertTrue(all(p.endswith("_2.png") for p in sum(top, [])))

    def test_equal_sizes_take_turns(self):
        images = {f"/d/a_{k}.png": (1, (9, 9)) for k in range(4)} | {f"/d/a_s{k}.png": (1, (5, 5)) for k in range(4)}
        plan = self.by_size(images)
        top = Counter(plan.items[i][0] for e in range(4) for i in range(8) if plan.entry(e, i))
        self.assertEqual(top, {f"/d/a_{k}.png": 2 for k in range(4)})

    def test_frames_of_one_size_all_get_a_turn(self):
        # 1 skin: 200 standing and 800 interaction frames. 250 slots a epoch, so four epochs cover 800.
        images = {f"/d/a_01_stand_{k:04d}.png": (1, (9, 9)) for k in range(200)}
        images |= {f"/d/a_01_inter_{k:04d}.png": (1, (20, 20)) for k in range(800)}
        plan = self.by_size(images, group=r"^(\w+?_\d+)_")
        self.assertEqual(plan.used(1), {p for p in images if "inter" in p})
        top = Counter(plan.items[i][0] for e in range(4) for i in range(1000) if plan.entry(e, i))
        self.assertEqual(set(top.values()), {1, 2})

    def test_any_mixture_and_repeats(self):
        images = {f"/{s}/{k}.png": (2, (100 * k + 1, 10)) for s in "ab" for k in range(5)}
        plan = self.by_size(images, "3072:30%,1024:20%,2560:50%", 1, None)  # Not listed by size.
        self.assertEqual(Counter(plan.entry(0, i) for i in range(20)), {0: 6, 1: 4, 2: 10})
        for s in "ab":
            sizes = [plan.entries[plan.entry(0, i)][0] for i in range(20) if plan.items[i][0][1] == s]
            self.assertEqual(sizes, [1024] * 2 + [2560] * 5 + [3072] * 3)
        with self.assertRaises(ValueError):
            self.by_size(images, group="skin")
        self.assertNotEqual(plan.text, Plan("3072:30%,1024:20%,2560:50%", 1, 42).text)
        for bad in (["--schedule-by", "size"], ["--schedule", "512", "--schedule-group", "a"],
                    ["--schedule", "512", "--schedule-by", "size", "--schedule-group", "("]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                train.options([*FILES, *bad])

    def test_rounds_serve_every_skin_alike(self):
        # 40 skins of 50 images, 10 of 150, one of 23 and one image trained 10 times.
        images = {f"/d/s{s}_{k}.png": (1, (k + 9, 9)) for s in range(50) for k in range(50 if s < 40 else 150)}
        images |= {f"/d/odd_{k}.png": (1, (9, 9)) for k in range(23)} | {"/d/one_0.png": (10, (9, 9))}
        plan = self.by_size(images, epochs=2, rounds=10)
        skin = lambda i: plan.items[i][0][3:].split("_")[0]
        for epoch in range(2):
            order = list(range(len(plan)))
            random.Random(epoch).shuffle(order)
            got = plan.phases(epoch, order)
            self.assertEqual(sorted(got), sorted(order))
            ends = plan.ends(epoch)
            self.assertEqual((len(ends), ends[-1]), (10, len(plan)))
            for a, b in zip([0, *ends], ends):
                part = got[a:b]
                sizes = [plan.entry(epoch, i) for i in part]
                self.assertEqual(sizes, sorted(sizes))  # One pass through the phases.
                each, large = Counter(map(skin, part)), Counter(skin(i) for i in part if plan.entry(epoch, i))
                for s in range(50):
                    self.assertEqual(each[f"s{s}"], 5 if s < 40 else 15)
                    self.assertIn(large[f"s{s}"], (1, 2) if s < 40 else (3, 4))
                self.assertIn(each["odd"], (2, 3))
                self.assertEqual(each["one"], 1)
            steps = [sum(plan.entry(epoch, i) for i in got[a:b]) for a, b in zip([0, *ends], ends)]
            self.assertLessEqual(max(steps) - min(steps), 2)  # The rounds as a whole are alike too.
            self.assertLessEqual(max(b - a for a, b in zip([0, *ends], ends)) - len(plan) // 10, 1)
            random.Random(9).shuffle(order)
            self.assertNotEqual(plan.phases(epoch, order), got)
            self.assertEqual(plan.ends(epoch), ends)

    def test_rates_fall_between_rounds(self):
        images = {f"/d/s{s}_{k}.png": (1, (k + 9, 9)) for s in range(7) for k in range(50)}
        plan = self.by_size(images, epochs=1, rounds=10)
        self.assertEqual(plan.rates(3), [(1, 245), (.75, 280), (.5, 315), (.25, 350)])
        self.assertEqual([f for f, _ in plan.rates(9)], [k / 10 for k in range(10, 0, -1)])
        plan.epochs = 2
        self.assertEqual(plan.rates(3), [(1, 595), (.75, 630), (.5, 665), (.25, 700)])
        few = self.by_size({f"/d/a_{k}.png": (1, (9, 9)) for k in range(3)}, epochs=1, rounds=8)
        ends = [end for _, end in few.rates(7)]
        self.assertEqual((ends[-1], ends), (3, sorted(set(ends))))
        for bad in (["--lr-fall-rounds", "1"], ["--schedule", "512", "--lr-fall-rounds", "1"],
                    ["--schedule", "512", "--schedule-rounds", "4", "--lr-fall-rounds", "4"]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                train.options([*FILES, *bad])
        train.options([*FILES, "--schedule", "512", "--schedule-rounds", "2", "--epochs", "2", "--lr-fall-rounds", "3"])

    def test_short_epochs(self):
        # The user's plan in small: skins of 50 and of 150, B whole, C 29 x 11, 2 epochs x 10 rounds, a stop every 2 rounds.
        images = {f"/d/s{s}_{k}.png": (1, (k + 9, 9)) for s in range(12) for k in range(50 if s < 10 else 150)}
        images |= {f"/d/B_{k}.png": (1, (k % 97 + 9, 9)) for k in range(425)} | {f"/d/C_{k}.png": (11, (k + 9, 9)) for k in range(29)}
        plan = self.by_size(images, "2560:75%,3072:25%", epochs=2, rounds=10)
        stops = plan.stops(2)
        self.assertEqual([k for _, k in stops], [2, 4, 6, 8, 10, 12, 14, 16, 18])
        self.assertEqual(stops[4][0], len(plan))  # The 5th short epoch ends with the 1st epoch
        group = lambda i: plan.items[i][0][3:].split("_")[0]
        seen = Counter()
        for epoch in range(2):
            order = list(range(len(plan)))
            random.Random(epoch).shuffle(order)
            got = plan.phases(epoch, order)
            ends = [step - epoch * len(plan) for step, _ in stops if 0 < step - epoch * len(plan) <= len(plan)]
            for a, b in zip([0, *ends], [*ends, len(plan)][:5]):
                part = got[a:b]
                each, large = Counter(map(group, part)), Counter(group(i) for i in part if plan.entry(epoch, i))
                for s in range(12):  # Every skin gives exactly a fifth. Its largest: 1 or 2 in a round (2.5 or 7.5 on average)
                    self.assertEqual(each[f"s{s}"], 10 if s < 10 else 30)
                    self.assertIn(large[f"s{s}"], (2, 3, 4) if s < 10 else (6, 7, 8, 9))
                self.assertIn(each["B"], (84, 85, 86))  # 42 or 43 in a round. B's 2,123 give 424 to 426
                self.assertIn(each["C"], (63, 64))
                self.assertIn(large["B"], (20, 21, 22))  # 10 or 11 of its largest in a round
                self.assertEqual(plan.entry(epoch, part[-1]), 1)  # It ends on the largest resolution, fit to judge
                seen.update(plan.items[i] for i in part)
        self.assertEqual(set(seen.values()), {2})  # Every copy once in each half of the run
        # After a resume the next stop comes. The learning rate falls in the last 2.5 short epochs, as in one run.
        self.assertEqual(plan.stops(2, stops[2][0] - 1)[0], stops[2])
        self.assertEqual(plan.stops(2, stops[2][0])[0], stops[3])
        self.assertEqual(plan.stops(2, stops[-1][0]), [])
        fall = plan.rates(5)[0][1]  # The full rate ends with round 15, in the middle of the 8th short epoch
        self.assertEqual(fall, len(plan) + plan.ends(1)[4])
        self.assertLess(stops[6][0], fall)
        self.assertLess(fall, stops[7][0])
        for bad in (["--stop-every-rounds", "2"], ["--schedule", "512", "--schedule-rounds", "2", "--stop-every-rounds", "2"],
                    ["--schedule", "512", "--schedule-rounds", "10", "--epochs", "2", "--stop-every-rounds", "2", "--audit", "3"]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                train.options([*FILES, *bad])
        train.options([*FILES, "--schedule", "512", "--schedule-rounds", "10", "--epochs", "2", "--stop-every-rounds", "2"])

    def test_noise_levels_are_spread(self):
        """--even-noise: every skin, its largest images, the copies and the epochs of an image cover the range evenly."""
        self.assertEqual([halves(n) for n in range(8)], [0, .5, .25, .75, .125, .625, .375, .875])
        rng = random.Random(3)
        images = {f"/a/skin{s}_{k}.png": (1, (rng.randrange(1000, 9000),) * 2) for s in range(46) for k in range(150 if s < 6 else 50)}
        images |= {f"/b/{k}.png": (1, (rng.randrange(1000, 4000),) * 2) for k in range(500)}
        images |= {f"/c/{k}.png": (11, (2000 + k, 2000)) for k in range(29)}
        plan = self.by_size(images, "2560:75%,3072:25%", 2, r"/(?:a/(skin\d+)_|(b)/|(c)/)", 10)
        self.assertEqual(sorted(stop - start for start, stop, _ in plan.groups), [50] * 40 + [150] * 6 + [319, 500])
        level = [[plan.level(e, i) for i in range(len(plan))] for e in range(2)]
        self.assertTrue(all(0 <= x < 1 for row in level for x in row))

        def worst(places, bins):
            """How far the fullest or emptiest of these equal parts of the range is from its share."""
            counts = Counter(int(x * bins) for x in places)
            return max(abs(counts[b] - len(places) / bins) for b in range(bins))

        for start, stop, _ in plan.groups:
            n = stop - start
            for e in range(2):
                self.assertLessEqual(worst(level[e][start:stop], 10), 2)
                top = [level[e][i] for i in range(start, stop) if plan.entry(e, i)]  # Those trained at 3072.
                self.assertIn(len(top), (n // 4, n // 4 + 1))
                self.assertLessEqual(worst(top, 5), 2)
            self.assertLessEqual(worst(level[0][start:stop] + level[1][start:stop], 20), 2)
        for i in range(len(plan)):
            self.assertAlmostEqual(abs(level[0][i] - level[1][i]), .5)
        copies = {}
        for i, (path, k) in enumerate(plan.items):
            if path.startswith("/c/"):
                copies.setdefault(path, []).append(level[0][i])
        self.assertEqual({len(c) for c in copies.values()}, {11})
        self.assertTrue(all(worst(c, 4) <= 1.25 for c in copies.values()))
        # A round trains one copy number of every image of C. With one order of the copies for all images it met
        # five narrow levels only (11 golden steps are almost 4/5 of the range): half of the tenths stayed empty.
        for e in range(2):
            order, ends = plan.phases(e, list(range(len(plan)))), [0, *plan.ends(e)]
            for first, last in zip(ends, ends[1:]):
                met = {int(level[e][i] * 10) for i in order[first:last] if plan.items[i][0].startswith("/c/")}
                self.assertGreaterEqual(len(met), 8)
        # Groups start at places of their own.
        starts = [level[0][start] for start, *_ in plan.groups]
        self.assertEqual(len(set(starts)), len(starts))
        again = self.by_size(images, "2560:75%,3072:25%", 2, r"/(?:a/(skin\d+)_|(b)/|(c)/)", 10)
        self.assertEqual([again.level(1, i) for i in range(len(again))], level[1])
        # More epochs later leave the first ones where they were. Without groups, all images are one.
        longer = Plan("2560:75%,3072:25%", 5, 42, "size", r"/(?:a/(skin\d+)_|(b)/|(c)/)", 10)
        longer.arrange(images)
        self.assertEqual([longer.level(1, i) for i in range(len(longer))], level[1])
        self.assertEqual(sorted(round((longer.level(e, 7) - longer.level(0, 7)) % 1, 6) for e in range(5)), [0, .125, .25, .5, .75])
        flat, _ = self.plan("2560:3,3072:1", 2)
        self.assertLessEqual(worst([flat.level(0, i) for i in range(1000)], 50), 2)
        # The places depend on the seed and on nothing else of the process: a resumed run must find them again.
        self.assertAlmostEqual(flat.level(0, 0), 0.9491785369322291, places=12)
        self.assertAlmostEqual(flat.level(1, 1), 0.0672125256821241, places=12)
        other = Plan("2560:3,3072:1", 2, 43)
        other.arrange({f"/d/{i}": (1, (10, 10)) for i in range(1000)})
        self.assertAlmostEqual(other.level(0, 0), 0.7478059321496323, places=12)
        copied = Plan("2560:3,3072:1", 2, 42, "size", r"/(c)/", 10)
        copied.arrange({f"/c/{k}.png": (11, (2000 + k, 2000)) for k in range(29)})
        self.assertAlmostEqual(copied.level(0, 0), 0.129518, places=6)  # Its copy 1 has the first place, 0.949179.
        for bad in (["--even-noise"], ["--even-noise", "--schedule", "512"], ["--even-noise", "--noise-levels", "pretrain"]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                train.options([*FILES, *bad])
        self.assertTrue(train.options([*FILES, "--mode", "stock", "--even-noise", "--schedule", "512", "--noise-levels", "pretrain"]).even_noise)

    def test_uneven_shares(self):
        # Shares hold in every epoch, and images take turns long before a 100 epoch cycle ends.
        plan, _ = self.plan("2560:67%,3072:33%", 3)
        for epoch in range(3):
            self.assertEqual(sum(plan.entry(epoch, i) for i in range(1000)), 330)
        turns = Counter(sum(plan.entry(e, i) for e in range(3)) for i in range(1000))
        self.assertGreater(turns[1], 950)

    def test_only_needed_images_are_cached(self):
        plan, datasets = self.plan("1024:5,2560:4,3072:1", 1)
        self.assertEqual([len(d.image_data) for d in datasets], [500, 400, 100])
        for i in range(1000):
            d, at = divmod(plan.index(0, i), 1000)
            self.assertIn(str(at), datasets[d].image_data)

    def test_index_follows_reshuffles(self):
        plan, datasets = self.plan("2560:1,3072:1", 2)
        path = plan.items[5][0]
        first = plan.index(0, 5)
        for d in datasets:
            d.bucket_manager.buckets[0].reverse()
            d.current_epoch = 1
        self.assertEqual(plan.index(0, 5) % 1000, 999 - first % 1000)
        self.assertEqual(f"/d/{datasets[0].bucket_manager.buckets[0][plan.index(0, 5) % 1000]}", path)


if __name__ == "__main__":
    unittest.main()
