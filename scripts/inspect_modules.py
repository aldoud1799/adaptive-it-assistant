import torch
from src.config import MODEL_NAME,LOAD_IN_4BIT,BNB_4BIT_QUANT_TYPE,BNB_4BIT_COMPUTE_DTYPE,BNB_4BIT_USE_DOUBLE_QUANT
from src.model import load_model,create_quantization_config

quantization_config = create_quantization_config(
        load_in_4bit=LOAD_IN_4BIT,
        quant_type=BNB_4BIT_QUANT_TYPE,
        compute_dtype=BNB_4BIT_COMPUTE_DTYPE,
        use_double_quant=BNB_4BIT_USE_DOUBLE_QUANT,
    )

model = load_model(MODEL_NAME,quantization_config,)

linear_names = sorted({
    name.split(".")[-1]
    for name, module in model.named_modules()
    if isinstance(module, torch.nn.Linear)
})

print(linear_names)

for name in linear_names:
    print(name)