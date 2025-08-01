import argparse
import torch
import random
import numpy as np
from llm_finetuner.utils.logging import log, setup_logger
from llm_finetuner.utils.config_loader import load_config
from llm_finetuner.data.data_loader import load_and_process_data
from llm_finetuner.models.model_factory import create_model_and_tokenizer
from llm_finetuner.training.trainer import get_trainer


def set_seed(seed: int):
    """设置随机种子以保证可复现性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="LLMFinetuner: A versatile LLM fine-tuning framework.")
    parser.add_argument(
        '--config',
        type=str,
        required=True,
        help='Path to the YAML configuration file.'
    )
    args = parser.parse_args()

    # 1. 加载配置
    config = load_config(args.config)
    log.info(f"Successfully loaded configuration from {args.config}")
    log.info(f"Starting experiment: {config.experiment_name}")

    # 2. 设置随机种子
    set_seed(config.seed)
    log.info(f"Random seed set to: {config.seed}")

    # 3. 创建模型和分词器
    # 这一步必须在数据加载之前，因为我们需要分词器来处理数据
    # 对于分类头任务，我们需要在创建模型前知道标签数量
    # 这是一个“鸡生蛋，蛋生鸡”的问题，我们在这里解决它
    if config.data.task_type in ["single_label_classification", "multi_label_classification"]:
        # 预先读取数据以确定标签数量
        from datasets import load_dataset
        temp_dataset = load_dataset('csv', data_files=config.data.path)['train']
        num_labels = len(set(temp_dataset[config.data.label_column]))
        config.data.num_labels = num_labels
        log.info(f"Discovered {num_labels} unique labels for classification task.")

    model, tokenizer = create_model_and_tokenizer(config)

    # 4. 加载和处理数据
    processed_datasets = load_and_process_data(config, tokenizer)
    train_dataset = processed_datasets['train']
    eval_dataset = processed_datasets.get('eval')

    # 将id2label和label2id附加到模型配置中，以便保存和推理
    if hasattr(train_dataset, 'id2label'):
        model.config.id2label = train_dataset.id2label
        model.config.label2id = train_dataset.label2id

    # 5. 初始化训练器
    trainer = get_trainer(
        config=config,
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset
    )

    # 6. 开始训练
    log.info("Starting model training...")
    trainer.train()
    log.info("Training finished.")

    # 7. 保存最终模型
    final_output_dir = f"{config.training.output_dir}/final_model"
    trainer.save_model(final_output_dir)
    log.info(f"Final model saved to {final_output_dir}")

    # 如果使用了LoRA，建议也将适配器单独保存
    if config.finetuning.method in ['lora', 'qlora']:
        log.info("Also saving PEFT adapter separately.")
        model.save_pretrained(final_output_dir)

    log.info("Experiment completed successfully.")


if __name__ == "__main__":
    main()