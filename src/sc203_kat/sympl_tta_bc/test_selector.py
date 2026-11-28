"""Small regressions for proposal alignment, full-sequence scoring and one-step TTA."""
from contextlib import nullcontext
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import torch
from torch import nn

try:
    from .selector import (BCSelector, EncodedView, VIEW_NAMES, alignment_fixture, align_probabilities,
                           entropy_and_vjp, flipped_expression, prepare_object, stable_permutation)
except ImportError:
    from selector import (BCSelector, EncodedView, VIEW_NAMES, alignment_fixture, align_probabilities,
                          entropy_and_vjp, flipped_expression, prepare_object, stable_permutation)


def panel_grid(crops):
    widths = [crop.shape[1] for crop in crops]
    canvas = Image.new("RGB", (sum(widths), 1 + max(crop.shape[0] for crop in crops)))
    offset = 0
    for index, crop in enumerate(crops):
        canvas.paste(Image.fromarray(crop), (offset, 1))
        canvas.putpixel((offset, 0), (index + 1, 0, 0))
        offset += crop.shape[1]
    return canvas


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5)
            self.embedding = nn.Embedding(12, 4)
            self.head = nn.Linear(4, 12)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, logits_to_keep, **kwargs):
        return SimpleNamespace(logits=self.head(self.embedding(input_ids).cumsum(dim=1))[:, -logits_to_keep:])


class ToySelector(BCSelector):
    def encode(self, view):
        ids = torch.tensor([[4, 5, 6, 7, 8]])
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        return EncodedView(view, inputs, [0, 1, 2, 3], [4, 5, 6, 7], [[0], [1, 2], [3]])

    def checkpoint_decoder(self):
        return nullcontext()


class SelectorTests(unittest.TestCase):
    def test_alignment_fixture(self):
        proof = alignment_fixture()
        self.assertEqual(proof["shuffled_displayed_to_original"][2], 0)
        self.assertGreater(proof["averaged_aligned"][0], 0.79)
        self.assertEqual(stable_permutation(3, "2", "chair"), stable_permutation(3, "2", "chair"))
        self.assertNotEqual(stable_permutation(3, "2", "chair"), [0, 1, 2])

    def test_distinct_grid_views_and_native_routes(self):
        frame = Image.new("RGB", (240, 80))
        for x in range(240):
            frame.paste((x, 0, 0), (x, 0, x + 1, 80))
        boxes = [[0.15, 0.5, 0.1, 0.4], [0.5, 0.5, 0.1, 0.4], [0.85, 0.5, 0.1, 0.4]]
        with tempfile.TemporaryDirectory() as tmp:
            item = prepare_object(frame, "leftmost chair", boxes, sample_id="7", object_id="chair-0",
                                  role="target", trace_dir=tmp, renderer=panel_grid)
            self.assertEqual([view.name for view in item.views], list(VIEW_NAMES))
            self.assertEqual(item.views[2].displayed_to_original, item.views[3].displayed_to_original)
            self.assertIn("rightmost chair", item.views[1].prompt)
            self.assertEqual(item.views[0].grid.getpixel((0, 0)), item.views[1].grid.getpixel((0, 0)))
            self.assertLess(item.views[0].grid.getpixel((0, 2))[0], item.views[1].grid.getpixel((0, 2))[0])
            self.assertEqual(len({view.sha256 for view in item.views}), 4)
            self.assertTrue(all(Path(view.path).is_file() for view in item.views))
            self.assertEqual(flipped_expression("left hand")[1], "ambiguous_native")
            self.assertEqual(flipped_expression("person to the left of the driver")[1], "ambiguous_native")
            empty = prepare_object(frame, "claim", [], sample_id="7", object_id="none",
                                   role="target", trace_dir=None, renderer=panel_grid)
            singleton = prepare_object(frame, "left hand", boxes[:1], sample_id="7", object_id="hand",
                                       role="target", trace_dir=None, renderer=panel_grid)
            no_update = ToySelector(ToyModel(), SimpleNamespace(tokenizer=None)).select([empty, singleton], "C")
            self.assertEqual(no_update["optimizer_steps"], 0)
            self.assertEqual([d["selected_index"] for d in no_update["decisions"]], [None, 0])

    def test_two_pass_vjp_matches_joint_entropy_gradient(self):
        parameter = torch.tensor([0.4, 0.1, -0.6], requires_grad=True)
        offsets = torch.tensor([[0., 1., -2.], [-1., -.5, 0.], [.1, .2, .3], [.8, .6, -.1]])
        orders = [[0, 1, 2], [0, 1, 2], [2, 0, 1], [2, 0, 1]]
        def distribution(index):
            return align_probabilities((parameter + offsets[index]).softmax(0), orders[index])

        distributions = [distribution(index) for index in range(4)]
        average = torch.stack(distributions).mean(0)
        joint = -(average * average.log()).sum()
        direct = torch.autograd.grad(joint, parameter)[0]
        _, _, gradient = entropy_and_vjp([value.detach() for value in distributions], 1)
        for index in range(4):
            distribution(index).backward(gradient)
        torch.testing.assert_close(direct, parameter.grad)

    def test_sequence_log_probability_and_step_isolation(self):
        frame = Image.new("RGB", (100, 100), "brown")
        item = prepare_object(frame, "chair", [[.2, .4, .2, .4], [.4, .4, .2, .4], [.8, .4, .2, .4]],
                              sample_id="sample", object_id="chair", role="viewer",
                              trace_dir=None, renderer=panel_grid)
        model = ToyModel()
        selector = ToySelector(model, SimpleNamespace(tokenizer=None))
        batch = selector.encode(item.views[0])
        logits = model(batch.inputs["input_ids"], logits_to_keep=1).logits[0, 0].log_softmax(0)
        extended = torch.cat([batch.inputs["input_ids"], torch.tensor([[1]])], dim=1)
        continuation = model(extended, logits_to_keep=1).logits[0, 0].log_softmax(0)
        expected = torch.stack([logits[0], logits[1] + continuation[2], logits[3]]).softmax(0)
        torch.testing.assert_close(selector.score(batch), expected)
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        b = selector.select([item], "B")
        c = selector.select([item, item], "C")
        c_again = selector.select([item, item], "C")
        b_again = selector.select([item], "B")
        self.assertEqual(b["optimizer_steps"], 0)
        self.assertEqual(c["optimizer_steps"], 1)
        self.assertEqual(c["prompt_init"]["token_ids"], [4, 5, 6, 7])
        self.assertGreater(c["soft_prompt_grad_norm"], 0.)
        self.assertEqual(c, c_again)
        self.assertEqual(b, b_again)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name])
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
