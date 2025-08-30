# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import List

from vllm.config import SchedulerConfig
from vllm.core.scheduler import Scheduler
from vllm.engine.output_processor.interfaces import (
    SequenceGroupOutputProcessor)
from vllm.engine.output_processor.stop_checker import StopChecker
from vllm.logger import init_logger
from vllm.sequence import (CompletionSequenceGroupOutput, SequenceGroup,
                           SequenceGroupOutput)
from vllm.transformers_utils.detokenizer import Detokenizer
from vllm.utils import Counter

logger = init_logger(__name__)


def single_step_process_prompt_logprob(
        sg_output_proc: SequenceGroupOutputProcessor, seq_group: SequenceGroup,
        output: CompletionSequenceGroupOutput) -> None:
    """Process prompt logprobs associated with the
    [`SequenceGroupOutput`][vllm.sequence.SequenceGroupOutput] for a given step.

    Do nothing if the output has no prompt logprobs.

    Account for the fact that transformers do not compute first-token logprobs.
    
    Args:
      sg_output_proc:
          [`SequenceGroupOutputProcessor`][vllm.engine.output_processor.interfaces.SequenceGroupOutputProcessor]
          instance
      seq_group: the output is associated with this
          [`SequenceGroup`][vllm.sequence.SequenceGroup]
      output: the [`SequenceGroupOutput`][vllm.sequence.SequenceGroupOutput]
          for a single scheduler step
    处理与给定步骤的SequenceGroupOutput关联的prompt logprobs。

    如果输出没有prompt logprobs,则不执行任何操作。

    考虑到transformers不计算第一个token的logprobs这一事实。
    
    Args:
      sg_output_proc: SequenceGroupOutputProcessor实例
      seq_group: 输出关联的SequenceGroup
      output: 单个调度器步骤的SequenceGroupOutput
    """
    prompt_logprobs = output.prompt_logprobs

    # If this is the first (or only) "chunk" of the prefill, we need
    # to prepend None to the list of prompt logprobs. The reason for this
    # is that for N prompt tokens, the Sampler will generate N-1 total
    # prompt logprobs during prefill since the token at idx 0 will not
    # have a logprob associated with it.
    # 如果这是预填充的第一个（或唯一）"块"，我们需要
    # 在prompt logprobs列表前面添加None。这样做的原因是
    # 对于N个prompt tokens，采样器在预填充期间会生成N-1个
    # 总的prompt logprobs，因为索引0处的token不会有
    # 与之关联的logprob。
    if prompt_logprobs is not None:
        if not seq_group.prompt_logprobs:
            # 在第一个块前添加None，因为第一个token没有logprob
            prompt_logprobs = [None] + prompt_logprobs
            seq_group.prompt_logprobs = []
        # 确保输出处理器有detokenizer
        assert hasattr(sg_output_proc, 'detokenizer')
        # 如果需要detokenize，并且输出处理器有detokenizer，则解码prompt logprobs
        if (seq_group.sampling_params.detokenize
                and sg_output_proc.detokenizer):
            sg_output_proc.detokenizer.decode_prompt_logprobs_inplace(
                seq_group,
                prompt_logprobs,
                position_offset=len(seq_group.prompt_logprobs))
        # 将prompt logprobs添加到序列组中
        seq_group.prompt_logprobs.extend(prompt_logprobs)


class SingleStepOutputProcessor(SequenceGroupOutputProcessor):
    """SequenceGroupOutputProcessor which handles "output processing" logic,
    which happens after the model returns generated token ids and before
    scheduling of the next batch. Output processing logic includes
    detokenization, and determining if a sequence is finished (e.g. via max len
    or eos token).

    The SingleStepOutputProcessor is specialized to the case where the model
    emits at most a single token per invocation, which precludes configurations
    such as speculative decoding or multi-step decoding. This enables beam
    search sampling, which requires forking/finishing/freeing sequences in a way
    that is currently difficult to schedule multiple steps ahead of time.
    处理"输出处理"逻辑的SequenceGroupOutputProcessor,这些逻辑发生在模型返回生成的token ids之后,在调度下一批之前。
    输出处理逻辑包括detokenization,以及确定序列是否完成(例如通过最大长度或eos token)。

    SingleStepOutputProcessor专门用于模型每次调用最多发出一个token的情况,
    这排除了推测解码或多步解码等配置。这启用了beam search采样,
    它需要以目前难以提前调度多个步骤的方式进行fork/finish/free序列。
    """

    def __init__(self, scheduler_config: SchedulerConfig,
                 detokenizer: Detokenizer, scheduler: List[Scheduler],
                 seq_counter: Counter, stop_checker: StopChecker):
        """初始化单步输出处理器。
        
        Args:
            scheduler_config: 调度器配置
            detokenizer: 用于将token ids转换回文本的detokenizer
            scheduler: 调度器列表
            seq_counter: 序列计数器
            stop_checker: 停止条件检查器
        """
        self.scheduler_config = scheduler_config
        self.detokenizer = detokenizer
        self.scheduler = scheduler
        self.seq_counter = seq_counter
        self.stop_checker = stop_checker

    def process_outputs(self, sequence_group: SequenceGroup,
                        outputs: List[SequenceGroupOutput],
                        is_async: bool) -> None:
        """Append all new tokens to sequences in the sequence group. Fork any
        surviving beam candidates; free any unsurviving ones.

        Invokes detokenizer to detokenize new tokens, and also marks sequences
        as finished if they meet stop conditions.
        
        is_async - Indicates whether this postprocessor runs in 
            parallel with the GPU forward pass and is processing 
            tokens from the previous step. If this is true, then
            no tokens need to be appended since it is already done
            externally (before the next schedule() call)
        将序列组中序列的所有新token追加。fork任何幸存的beam候选;
        释放任何未幸存的候选。

        调用detokenizer来detokenize新token,如果序列满足停止条件,
        也会标记序列为完成。
        
        Args:
            sequence_group: 要处理的序列组
            outputs: 输出列表
            is_async: 指示此后处理器是否与GPU前向传播并行运行,
                并处理来自前一步的token。如果为true则不需要追加token,
                因为它已经在外部完成(在下一个schedule()调用之前)
        """
        assert (len(outputs) == 1
                ), f"{type(self)} does not support multiple outputs per step"
        return self._process_sequence_group_outputs(sequence_group, outputs[0],
                                                    is_async)

    def process_prompt_logprob(self, seq_group: SequenceGroup,
                               outputs: List[SequenceGroupOutput]) -> None:
        """Process prompt logprobs associated with one step of a single-step-
        scheduled computation.
        
        Args:
          seq_group: the output is associated with this
              [`SequenceGroup`][vllm.sequence.SequenceGroup]
          outputs: the
              [`SequenceGroupOutput`][vllm.sequence.SequenceGroupOutput]
              for a single scheduler step
        处理与单步调度计算的一个步骤关联的prompt logprobs。
        
        Args:
          seq_group: 输出关联的SequenceGroup
          outputs: 单个调度器步骤的SequenceGroupOutput
        """
        assert len(outputs) == 1, "Single step should only have 1 output."
        output = outputs[0]
        assert isinstance(output, CompletionSequenceGroupOutput)
        single_step_process_prompt_logprob(self, seq_group, output)

    def _process_sequence_group_outputs(self, seq_group: SequenceGroup,
                                        outputs: SequenceGroupOutput,
                                        is_async: bool) -> None:
        """处理序列组输出的核心方法。
        
        Args:
            seq_group: 要处理的序列组
            outputs: 模型输出
            is_async: 是否为异步处理
        """
        # 获取序列组的采样参数
        sampling_params = seq_group.sampling_params
        # 获取第一个样本（单步处理只有一个样本）
        sample = outputs.samples[0]
        seq = seq_group.first_seq
        # 如果非异步处理，则追加token id、logprobs和output_embed
        if not is_async:
            # 关键步骤：将生成的token ID、logprobs和embedding添加到序列中
            seq.append_token_id(sample.output_token, sample.logprobs,
                                sample.output_embed)
        # 如果需要detokenize，并且有detokenizer，则解码序列
        if sampling_params.detokenize and self.detokenizer:
            # 将token ids转换为文本，返回新字符数
            new_char_count = self.detokenizer.decode_sequence_inplace(
                seq, sampling_params)
        else:
            new_char_count = 0
        # 检查停止条件
        # 根据停止条件（如最大长度、EOS token等）判断序列是否应该停止
        self.stop_checker.maybe_stop_sequence(
            seq,
            new_char_count,
            sampling_params,
            lora_req=seq_group.lora_request,
        )
        # 如果序列已完成，释放相关资源
        if seq.is_finished():
            for scheduler in self.scheduler:
                scheduler.free_seq(seq)
