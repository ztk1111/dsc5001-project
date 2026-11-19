import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from src.evaluate import paired_selection_gaps
from src.features import build_set_a, campaign_cutoffs
from src.models_v2 import LONG_COLS, NUMA_COLS, SeqNet, score_checkpoint
from src.sequences import build_sequences
from src.train_v2 import early_stop_indices


class TemporalContractTest(unittest.TestCase):
    def test_sequence_excludes_cutoff_and_late_response(self):
        cutoff = pd.Timestamp("2022-02-10 08:00")
        sample = pd.DataFrame({
            "message_id": [41, 42, 43], "client_id": [1, 2, 3],
            "campaign_type": ["bulk"] * 3, "campaign_id": [5] * 3,
            "sent_at": [cutoff, cutoff + pd.Timedelta(days=1), cutoff],
        })
        earlier = pd.DataFrame({
            "message_id": list(range(33)) + [40], "client_id": [1] * 33 + [2],
            "campaign_type": ["bulk"] * 34, "campaign_id": [4] * 34,
            "sent_at": [cutoff - pd.Timedelta(days=days) for days in range(33, 0, -1)]
                       + [cutoff - pd.Timedelta(days=1)],
        })
        events = pd.concat([earlier, sample], ignore_index=True)
        events["opened_first_time_at"] = pd.NaT
        events["clicked_first_time_at"] = pd.NaT
        events.loc[33, "opened_first_time_at"] = cutoff
        events.loc[33, "clicked_first_time_at"] = cutoff + pd.Timedelta(hours=1)
        arrays = build_sequences(sample, events)
        np.testing.assert_array_equal(arrays["seq_mask"].sum(axis=1), [32, 1, 0])
        np.testing.assert_array_equal(arrays["seq_type"][1, :2], [1, 0])
        self.assertAlmostEqual(arrays["seq_dt"][0, 0], np.log1p(32), places=6)
        context = build_set_a(sample, campaign_cutoffs(sample, events))
        self.assertEqual(context["send_dow"].nunique(), 1)

    def test_gru_reads_single_event(self):
        torch.manual_seed(42)
        model = SeqNet(1, "gru").eval()
        event = torch.tensor([[1, 0], [3, 0], [0, 0]])
        mask = event.ne(0)
        output = model(event, mask.float(), mask, torch.zeros(3, len(LONG_COLS)),
                       torch.zeros(3, len(NUMA_COLS)), torch.zeros(3, dtype=torch.long))
        self.assertFalse(torch.isclose(output[0], output[1]).item())
        self.assertTrue(torch.isfinite(output).all().item())

    def test_early_stop_is_purged_and_campaign_disjoint(self):
        start = pd.Timestamp("2022-02-01")
        sample = pd.DataFrame({
            "campaign_type": ["bulk"] * 4,
            "campaign_id": [1, 2, 2, 3],
            "sent_at": [start + pd.Timedelta(days=days) for days in (0, 8, 12, 15)],
        })
        cutoff = sample.groupby("campaign_id")["sent_at"].transform("min")
        train, stop = early_stop_indices(sample, cutoff, np.arange(len(sample)))
        np.testing.assert_array_equal(train, [0, 1])
        np.testing.assert_array_equal(stop, [3])

    def test_bootstrap_resamples_weeks_not_individual_campaigns(self):
        keys = ["campaign_type", "campaign_id"]
        starts = pd.DataFrame({
            "campaign_type": ["bulk"] * 3, "campaign_id": [1, 2, 3],
            "start": pd.to_datetime(["2022-02-07", "2022-02-08", "2022-02-14"]),
        }).set_index(keys)["start"]
        scores = starts.reset_index()[keys].assign(capacity=0.1)
        per = pd.concat([scores.assign(model="B", precision_at_k=[0.3, 0.5, 0.6]),
                         scores.assign(model="A", precision_at_k=0.1)])
        result = paired_selection_gaps(per, starts, [("B", "A")]).iloc[0]
        self.assertEqual(result["n_blocks"], 2)
        self.assertAlmostEqual(result["mean_gap"], (0.2 + 0.4 + 0.5) / 3)
        self.assertAlmostEqual(result["ci_low"], 0.3)
        self.assertAlmostEqual(result["ci_high"], 0.5)

    def test_checkpoint_reloads_weights_and_preprocessing(self):
        model_args = {"n_topics": 1, "mode": "gru", "hidden": 8}
        model = SeqNet(**model_args).eval()
        event = torch.tensor([[3, 0]])
        mask = event.ne(0)
        with torch.no_grad():
            expected = model(event, mask.float(), mask, torch.zeros(1, len(LONG_COLS)),
                             torch.zeros(1, len(NUMA_COLS)), torch.tensor([1])).sigmoid()
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.pt"
            torch.save({
                "state_dict": model.state_dict(), "model_args": model_args,
                "topic_vocab": {"known": 0}, "seq_len": 2,
                "long_scaler": [[0] * len(LONG_COLS)] * 2 + [[1] * len(LONG_COLS)],
                "context_scaler": [[0] * len(NUMA_COLS)] * 2 + [[1] * len(NUMA_COLS)],
            }, checkpoint)
            actual = score_checkpoint(checkpoint, {
                "long": np.full((1, len(LONG_COLS)), np.nan),
                "num_a": np.zeros((1, len(NUMA_COLS))), "topic": np.array(["new"]),
            }, {"seq_type": event.numpy(), "seq_mask": mask.numpy(),
                "seq_dt": mask.float().numpy()})
        np.testing.assert_allclose(actual, expected.numpy())


if __name__ == "__main__":
    unittest.main()
