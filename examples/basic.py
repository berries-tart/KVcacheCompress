
import os
import json
os.environ["VLLM_USE_V1"] = "0"  # 禁用v1，启用v0

from vllm import LLM, SamplingParams

prompts = [
    "Hello, my name is",
    "The president of the United States is",
    "The capital of France is",
    "The future of AI is",
]
# Create a sampling params object.
sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=16)


def main():
    # Create an LLM.
    llm = LLM(
        model="model/Llama-3.2-1B-Instruct",
        enable_chunked_prefill=False,
        enforce_eager=True,
        # 前面的参数无需改动
        # 控制snapkv压缩是否实施
        enable_snapkv=True,
        # 确定算法中使用的观察窗口长度
        snapkv_window_size=2,
        # 大于这个长度的压缩为这个长度
        snapkv_max_capacity_prompt=4,
        # 算法中的池化参数
        snapkv_kernel_size=2,
        # 不用改
        snapkv_pooling_method="avgpool",
    )
    # Generate texts from the prompts.
    # The output is a list of RequestOutput objects
    # that contain the prompt, generated text, and other information.
    outputs = llm.generate(prompts, sampling_params)
    # Print the outputs.
    print("\nGenerated Outputs:\n" + "-" * 60)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt:    {prompt!r}")
        print(f"Output:    {generated_text!r}")
        print("-" * 60)


if __name__ == "__main__":
    main()
