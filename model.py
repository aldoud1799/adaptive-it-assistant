from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
from peft import prepare_model_for_kbit_training
import torch



def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer

def create_quantization_config(
    load_in_4bit,
    quant_type,
    compute_dtype,
    use_double_quant,
):
    return BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=use_double_quant,
    )


def load_model(
    model_name,
    quantization_config,
):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
    )

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    model.config.use_cache = False

    return model