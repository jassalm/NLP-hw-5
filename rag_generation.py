import torch
from typing import List
from lsh_vector_db import LSHVectorDB
from embeddings import get_embeddings


def generate_answer(question, model=None, tokenizer=None, max_length=512, temperature=0.7):
    import inspect
    frame = inspect.currentframe().f_back
    globals_dict = frame.f_globals
    
    if model is None:
        model = globals_dict.get('model')
    if tokenizer is None:
        tokenizer = globals_dict.get('tokenizer')
    
    if model is None or tokenizer is None:
        raise ValueError("model и tokenizer должны быть переданы или определены глобально")
    
    messages = [{"role": "user", "content": question}]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt")
    
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_length,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "assistant" in generated_text.lower():
        answer = generated_text.split("assistant")[-1].strip()
    else:
        answer = generated_text[len(text):].strip()
    
    return answer


def generate_rag_answer(query: str, vector_db: LSHVectorDB, chunk_metadata: List[dict],
                        embedding_model=None, embedding_tokenizer=None, device=None,
                        generation_model=None, generation_tokenizer=None,
                        top_k: int = 5, max_context_length: int = 2000,
                        temperature: float = 0.7, top_p: float = 0.9,
                        max_new_tokens: int = 512) -> str:
    import inspect
    frame = inspect.currentframe().f_back
    globals_dict = frame.f_globals
    
    if embedding_model is None:
        embedding_model = globals_dict.get('embedding_model')
    if embedding_tokenizer is None:
        embedding_tokenizer = globals_dict.get('embedding_tokenizer')
    if device is None:
        device = globals_dict.get('device')
        if device is None:
            import torch
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if generation_model is None:
        generation_model = globals_dict.get('model')
    if generation_tokenizer is None:
        generation_tokenizer = globals_dict.get('tokenizer')
    
    if embedding_model is None or embedding_tokenizer is None or generation_model is None or generation_tokenizer is None:
        raise ValueError("Необходимые модели и токенизаторы должны быть переданы или определены глобально")
    
    query_embedding = get_embeddings([query], embedding_model, embedding_tokenizer, device, batch_size=1)[0]
    search_results = vector_db.search(query_embedding, top_k=top_k)
    
    if not search_results:
        return "Извините, не удалось найти релевантную информацию в базе рецептов."
    
    context_parts = []
    total_length = 0
    seen_recipes = set()
    
    for chunk_idx, similarity in search_results:
        metadata = chunk_metadata[chunk_idx]
        recipe_idx = metadata['recipe_idx']
        
        if recipe_idx in seen_recipes:
            continue
        
        recipe_name = metadata['recipe_name']
        ingredients = metadata['ingredients']
        chunk_text = metadata['chunk_text']
        
        recipe_info = f"""Рецепт: {recipe_name}
                        Ингредиенты: {ingredients}
                        Описание: {chunk_text}"""
        
        recipe_length = len(recipe_info)
        if total_length + recipe_length > max_context_length and context_parts:
            break
        
        context_parts.append(recipe_info)
        seen_recipes.add(recipe_idx)
        total_length += recipe_length
    
    context = "\n\n".join(context_parts)
    
    prompt = f"""Ты кулинарный ассистент. Твоя задача - отвечать на вопросы о рецептах, используя ТОЛЬКО информацию из предоставленных ниже рецептов. 

ВАЖНО:
- Используй ТОЛЬКО информацию из предоставленных рецептов
- Не придумывай факты, которых нет в рецептах
- Если информации недостаточно, честно скажи об этом
- Отвечай кратко и по делу

Рецепты из базы данных:
{context}

Вопрос пользователя: {query}

Ответ:"""
    
    messages = [{"role": "user", "content": prompt}]
    text = generation_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    inputs = generation_tokenizer(text, return_tensors="pt")
    
    device_gen = next(generation_model.parameters()).device
    inputs = {k: v.to(device_gen) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = generation_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=top_p,
            pad_token_id=generation_tokenizer.eos_token_id,
            eos_token_id=generation_tokenizer.eos_token_id
        )
    
    generated_text = generation_tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "Ответ:" in generated_text:
        answer = generated_text.split("Ответ:")[-1].strip()
    elif "assistant" in generated_text.lower():
        answer = generated_text.split("assistant")[-1].strip()
    else:
        answer = generated_text[len(text):].strip()
    
    return answer

