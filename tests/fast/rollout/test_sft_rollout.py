from tests.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="stage-a-cpu", labels=[])

from argparse import Namespace

import pytest

from miles.rollout import sft_rollout
from miles.utils.types import Sample


class _FakeMaskGenerator:
    def __init__(self, loss_mask: list[int]):
        self.chat_template_kwargs = {}
        self.loss_mask = loss_mask

    def get_loss_mask(self, messages, tools=None):
        return list(range(len(self.loss_mask))), list(self.loss_mask)

    def get_response_lengths(self, loss_masks):
        return [len(mask[mask.index(1) :]) if 1 in mask else 0 for mask in loss_masks]


class _FakeDataBuffer:
    def __init__(self, samples: list[Sample]):
        self.samples = samples

    def get_samples(self, n):
        return [[sample] for sample in self.samples]


@pytest.mark.parametrize(
    "loss_mask,response_length,response_mask",
    [
        ([0, 0, 1, 1, 0, 1], 4, [1, 1, 0, 1]),
        # Fully masked sample: one zero-weight response token, never the whole mask.
        ([0, 0, 0, 0], 1, [0]),
    ],
    ids=["trained", "fully_masked"],
)
def test_response_mask_matches_response_length(monkeypatch, loss_mask, response_length, response_mask):
    monkeypatch.setattr(sft_rollout, "TOKENIZER", object())
    monkeypatch.setattr(sft_rollout, "PROCESSOR", object())
    monkeypatch.setattr(sft_rollout, "MASK_GENERATOR", _FakeMaskGenerator(loss_mask))
    monkeypatch.setattr(sft_rollout, "SAMPLE_PRINTED", True)
    args = Namespace(
        rollout_global_dataset=True, rollout_batch_size=1, loss_mask_type="qwen", apply_chat_template_kwargs=None
    )
    sample = Sample(prompt=[{"role": "user", "content": "Q"}], metadata={})

    (group,) = sft_rollout.generate_rollout(args, 0, _FakeDataBuffer([sample]))

    (out,) = group
    assert out.response_length == response_length
    assert out.loss_mask == response_mask
    out.validate()


def test_template_kwargs_and_per_turn_mask(monkeypatch):
    class Tokenizer:
        def apply_chat_template(self, messages, *, reasoning_effort, enable_thinking, tools, **kwargs):
            assert reasoning_effort == "low"
            assert enable_thinking is False
            assert tools == [{"type": "function"}]
            assert kwargs == {"return_assistant_tokens_mask": True, "return_dict": True, "tokenize": True}
            return {"input_ids": list(range(8)), "assistant_masks": [0, 1, 1, 0, 1, 1, 1, 0]}

    monkeypatch.setattr(sft_rollout, "TOKENIZER", Tokenizer())
    monkeypatch.setattr(sft_rollout, "PROCESSOR", object())
    args = Namespace(
        rollout_global_dataset=True,
        rollout_batch_size=1,
        loss_mask_type="chat_template",
        apply_chat_template_kwargs={"reasoning_effort": "xhigh", "enable_thinking": False},
    )
    sample = Sample(
        prompt=[{"role": "assistant", "step_loss_mask": 0}, {"role": "assistant"}],
        metadata={"tools": [{"type": "function"}], "chat_template_kwargs": {"reasoning_effort": "low"}},
    )
    (group,) = sft_rollout.generate_rollout(args, 0, _FakeDataBuffer([sample]))
    (out,) = group
    assert out.response_length == 4
    assert out.loss_mask == [1, 1, 1, 0]
    out.validate()


def test_qwen3_prefix_length_uses_each_samples_template_kwargs(monkeypatch):
    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {"input_ids": list(text.encode())}

        def apply_chat_template(
            self, messages, *, enable_thinking, preserve_thinking, tokenize, add_generation_prompt=False, **kwargs
        ):
            assert preserve_thinking
            prefix = "A<think>" if enable_thinking else "A<think></think>"
            text = "".join(
                ("U" if msg["role"] == "user" else prefix) + msg["content"] + "<|im_end|>\n" for msg in messages
            )
            if add_generation_prompt:
                text += prefix
            return list(text.encode()) if tokenize else text

    monkeypatch.setattr(sft_rollout, "TOKENIZER", Tokenizer())
    monkeypatch.setattr(sft_rollout, "PROCESSOR", object())
    monkeypatch.setattr(sft_rollout, "MASK_GENERATOR", None)
    args = Namespace(
        rollout_global_dataset=True,
        rollout_batch_size=3,
        loss_mask_type="qwen3",
        apply_chat_template_kwargs={
            "enable_thinking": True,
            "preserve_thinking": True,
            "add_generation_prompt": False,
        },
    )
    messages = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "answer"}]
    samples = [
        Sample(prompt=messages, metadata={"chat_template_kwargs": {"enable_thinking": False}}),
        Sample(prompt=messages, metadata={}),
        Sample(prompt=messages, metadata={"chat_template_kwargs": {"enable_thinking": False}}),
    ]
    outputs = sft_rollout.generate_rollout(args, 0, _FakeDataBuffer(samples))
    for (out,), prefix in zip(outputs, ["A<think></think>", "A<think>", "A<think></think>"], strict=True):
        assert bytes(out.tokens).decode() == f"UQ<|im_end|>\n{prefix}answer<|im_end|>\n"
        assert out.response_length == len("answer<|im_end|>\n")
        assert out.loss_mask == [1] * len("answer<|im_end|>") + [0]


def test_qwen_template_keeps_full_conversation_ids_and_masks_only_prefix(monkeypatch):
    messages = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]
    tokens = [9, 1, 2, 3, 2, 4, 5, 6]

    class Tokenizer:
        def apply_chat_template(self, conversation, **kwargs):
            assert conversation == messages
            assert kwargs["enable_thinking"] is False
            return {"input_ids": tokens.copy(), "assistant_masks": [0, 1, 1, 1, 1, 1, 1, 0]}

        def encode(self, text, *, add_special_tokens):
            assert text == "<think>\n\n</think>\n\n"
            return [1, 2, 3, 2]

    monkeypatch.setattr(sft_rollout, "TOKENIZER", Tokenizer())
    monkeypatch.setattr(sft_rollout, "PROCESSOR", object())
    args = Namespace(
        rollout_global_dataset=True,
        rollout_batch_size=1,
        loss_mask_type="qwen3_chat_template",
        apply_chat_template_kwargs={"enable_thinking": True},
    )
    sample = Sample(prompt=messages, metadata={"chat_template_kwargs": {"enable_thinking": False}})
    ((out,),) = sft_rollout.generate_rollout(args, 0, _FakeDataBuffer([sample]))
    assert out.tokens == tokens
    assert out.loss_mask == [1, 1, 0]
