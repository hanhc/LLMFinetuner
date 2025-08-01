import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM, pipeline
from peft import PeftModel
from llm_finetuner.utils.logging import log


def main():
    parser = argparse.ArgumentParser(description="Inference with a fine-tuned model.")
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the fine-tuned model directory (e.g., outputs/qwen1.5-lora-head/final_model).')
    parser.add_argument('--task_type', type=str, required=True, choices=['classification_head', 'generative'],
                        help='Type of the fine-tuned model.')
    parser.add_argument('--base_model', type=str,
                        help='Path to the base model, required for PEFT models (e.g., qwen/Qwen1.5-0.5B).')
    parser.add_argument('--text', type=str, default="今天天气不错，心情很好。", help='Text to classify.')

    args = parser.parse_args()

    # 对于PEFT模型，需要先加载基础模型，再加载适配器
    if args.base_model:
        log.info(f"Loading base model from {args.base_model}")
        if args.task_type == 'classification_head':
            model = AutoModelForSequenceClassification.from_pretrained(
                args.base_model,
                trust_remote_code=True,
                device_map="auto",
                torch_dtype=torch.bfloat16
            )
        else:  # generative
            model = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                trust_remote_code=True,
                device_map="auto",
                torch_dtype=torch.bfloat16
            )

        log.info(f"Loading PEFT adapter from {args.model_path}")
        model = PeftModel.from_pretrained(model, args.model_path)
        # 如果需要，可以合并权重
        # model = model.merge_and_unload()
    else:
        log.info(f"Loading full fine-tuned model from {args.model_path}")
        if args.task_type == 'classification_head':
            model = AutoModelForSequenceClassification.from_pretrained(
                args.model_path,
                trust_remote_code=True,
                device_map="auto"
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_path,
                trust_remote_code=True,
                device_map="auto"
            )

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    log.info("Model and Tokenizer loaded.")

    # --- 推理 ---
    if args.task_type == 'classification_head':
        log.info("Performing inference using classification pipeline.")
        classifier = pipeline("text-classification", model=model, tokenizer=tokenizer, device=model.device)
        result = classifier(args.text)
        print("\n--- Inference Result ---")
        print(f"Text: {args.text}")
        print(f"Prediction: {result}")

    elif args.task_type == 'generative':
        log.info("Performing inference using generative approach.")
        # 构建与训练时一致的prompt
        # 在真实场景中，这个prompt模板也应该从配置中读取
        labels = ["喜悦", "厌恶", "悲伤", "愤怒"]
        messages = [
            {"role": "system",
             "content": "你是一个专业的文本分类助手。请根据提供的文本，从给定的标签中选择一个最合适的。"},
            {"role": "user", "content": f"文本: \"{args.text}\"\n从以下标签中选择: [{', '.join(labels)}]"}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, device=model.device)

        # generation_kwargs可以精细调控生成过程
        outputs = pipe(prompt, max_new_tokens=10, do_sample=False)
        generated_text = outputs[0]['generated_text']

        # 从完整输出中提取模型生成的部分
        assistant_response = generated_text.split("<|im_end|>\nassistant\n")[1]

        print("\n--- Inference Result ---")
        print(f"Text: {args.text}")
        print(f"Generated Response: {assistant_response.strip()}")


if __name__ == '__main__':
    main()