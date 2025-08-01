import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig
)
from peft import get_peft_model, LoraConfig
from llm_finetuner.utils.logging import log

def create_model_and_tokenizer(config):
    """
    模型和分词器创建工厂。
    根据配置加载基础模型、应用量化、添加LoRA适配器和分类头。
    """
    log.info(f"Loading model: {config.model.model_name_or_path}")

    # 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.model_name_or_path,
        trust_remote_code=config.model.get('trust_remote_code', False),
        padding_side=config.tokenizer.padding_side,
    )
    # 为没有默认pad_token的模型设置pad_token
    if tokenizer.pad_token is None:
        log.warning("Tokenizer does not have a pad_token. Setting it to eos_token.")
        tokenizer.pad_token = tokenizer.eos_token

    # 配置量化（针对QLoRA）
    quantization_config = None
    if config.finetuning.method == "qlora":
        log.info("Setting up QLoRA quantization config.")
        q_config = config.finetuning.quantization_config
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=q_config.load_in_4bit,
            bnb_4bit_quant_type=q_config.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=getattr(torch, q_config.bnb_4bit_compute_dtype),
            bnb_4bit_use_double_quant=q_config.bnb_4bit_use_double_quant,
        )

    # 根据任务类型选择模型架构
    task_type = config.data.task_type

    if task_type in ["single_label_classification", "multi_label_classification"]:
        log.info("Loading model for Sequence Classification.")
        # 需要先获取label数量
        # 这是一个小小的耦合，但难以避免。更好的方式是在数据处理后动态传入。
        # 我们将在主脚本中处理这个问题。
        num_labels = config.data.get('num_labels', None)
        if num_labels is None:
            raise ValueError("`num_labels` must be set in config.data for classification tasks.")

        model = AutoModelForSequenceClassification.from_pretrained(
            config.model.model_name_or_path,
            num_labels=num_labels,
            quantization_config=quantization_config,
            trust_remote_code=config.model.get('trust_remote_code', False),
            torch_dtype=torch.bfloat16 if config.training.bf16 else (
                torch.float16 if config.training.fp16 else torch.float32),
            device_map="auto"
        )
        model.config.pad_token_id = tokenizer.pad_token_id

    elif task_type == "generative_classification":
        log.info("Loading model for Causal LM.")
        model = AutoModelForCausalLM.from_pretrained(
            config.model.model_name_or_path,
            quantization_config=quantization_config,
            trust_remote_code=config.model.get('trust_remote_code', False),
            torch_dtype=torch.bfloat16 if config.training.bf16 else (
                torch.float16 if config.training.fp16 else torch.float32),
            device_map="auto"  # 自动分配设备，对多GPU友好
        )
    else:
        raise ValueError(f"Unsupported task type for model factory: {task_type}")

    # 应用PEFT（LoRA/QLoRA）
    if config.finetuning.method in ["lora", "qlora"]:
        log.info(f"Applying {config.finetuning.method.upper()} using PEFT.")
        lora_config_params = config.finetuning.lora_config
        peft_config = LoraConfig(**lora_config_params)
        model = get_peft_model(model, peft_config)
        log.info("PEFT model created successfully.")
        model.print_trainable_parameters()

    return model, tokenizer