import os
import wandb
from transformers import Trainer, TrainingArguments, DataCollatorWithPadding
from llm_finetuner.utils.logging import log
from llm_finetuner.utils.metrics import compute_classification_metrics, compute_generative_metrics


def get_trainer(config, model, tokenizer, train_dataset, eval_dataset=None) -> Trainer:
    """
    创建并返回一个Hugging Face Trainer实例。
    """
    log.info("Initializing Trainer.")

    # 设置W&B
    if config.callbacks.use_wandb:
        os.environ["WANDB_PROJECT"] = config.callbacks.wandb_project
        log.info(f"Weights & Biases integration enabled. Project: {os.environ['WANDB_PROJECT']}")
        # 可以在这里添加 wandb.init()，但Trainer会自动处理
    else:
        # 明确禁用W&B，避免Trainer的默认行为
        os.environ["WANDB_DISABLED"] = "true"
        log.info("Weights & Biases integration disabled.")

    # 训练参数
    training_args = TrainingArguments(
        output_dir=config.training.output_dir,
        report_to="wandb" if config.callbacks.use_wandb else "tensorboard",
        **config.training
    )

    # 数据收集器
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 评估指标函数
    compute_metrics = None
    if config.data.task_type in ["single_label_classification", "multi_label_classification"]:
        compute_metrics = compute_classification_metrics
    elif config.data.task_type == "generative_classification":
        # 对于生成式任务，标准的compute_metrics比较棘手，
        # 因为需要解码和解析文本。通常在训练后单独评估。
        log.warning("Generative task evaluation is complex and not computed during training by default.")
        compute_metrics = None

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    return trainer