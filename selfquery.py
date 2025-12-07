import re
import numpy as np
import torch
from typing import Dict, List
from lsh_vector_db import LSHVectorDB


def extract_metadata_from_query(query: str, model=None, tokenizer=None) -> Dict:
    metadata = _extract_metadata_manual_improved(query)
    return metadata


def _extract_metadata_manual_improved(query: str) -> Dict:
    query_lower = query.lower()
    
    common_ingredients = {
        'клубника', 'клубник', 'манго', 'шоколад', 'шоколадн', 'курица', 'куриц', 
        'овощи', 'овощ', 'мясо', 'мясн', 'рыба', 'рыбн', 
        'сыр', 'яйца', 'яйц', 'молоко', 'лук', 'луков', 'помидоры', 'помидор', 
        'огурцы', 'огурец', 'морковь', 'морков', 'картофель', 'картошк', 
        'капуста', 'капуст', 'перец', 'чеснок', 'майонез', 'сметана',
        'мука', 'сахар', 'масло', 'сливочное', 'растительное'
    }
    
    exclude_ingredients = []
    exclude_patterns = [
        r'без\s+([а-яё]+)',
        r'исключая\s+([а-яё]+)',
        r'но\s+без\s+([а-яё]+)',
        r',\s+но\s+без\s+([а-яё]+)',
    ]
    
    for pattern in exclude_patterns:
        matches = re.findall(pattern, query_lower)
        for match in matches:
            if isinstance(match, tuple):
                match = match[0] if match else ''
            ingredient = match.strip()
            if ingredient and len(ingredient) > 2 and ingredient not in ['что', 'то', 'это', 'для', 'как', 'или', 'и']:
                exclude_ingredients.append(ingredient)
    
    include_ingredients = []
    
    with_and_pattern = re.findall(r'\bс\s+([а-яё]+)\s+и\s+([а-яё]+)', query_lower)
    for match in with_and_pattern:
        if len(match) == 2:
            ing1, ing2 = match
            ing1_base = ing1.rstrip('амиямиуюое')
            ing2_base = ing2.rstrip('амиямиуюое')
            if len(ing1_base) > 2 and ing1_base not in ['и']:
                include_ingredients.append(ing1_base)
            if len(ing2_base) > 2 and ing2_base not in ['и']:
                include_ingredients.append(ing2_base)
    
    with_pattern = re.findall(r'\bс\s+([а-яё]+)(?!\s+и\s+[а-яё]+)(?:\s|$|,)', query_lower)
    for match in with_pattern:
        if match and match not in ['и']:
            ing_base = match.rstrip('амиямиуюое')
            if len(ing_base) > 2 and ing_base not in include_ingredients and ing_base not in ['и']:
                include_ingredients.append(ing_base)
    
    if 'клубничн' in query_lower:
        if 'клубника' not in include_ingredients:
            include_ingredients.append('клубника')
    if 'шоколадн' in query_lower:
        if 'шоколад' not in include_ingredients:
            include_ingredients.append('шоколад')
    
    for ingredient in common_ingredients:
        if ingredient in query_lower:
            is_excluded = (f'без {ingredient}' in query_lower or f'но без {ingredient}' in query_lower)
            if not is_excluded:
                ing_base = ingredient.rstrip('аяуюоеыйий')
                if (ing_base not in include_ingredients and 
                    ingredient not in include_ingredients and
                    not any(ing_base in ing or ing in ing_base for ing in include_ingredients)):
                    include_ingredients.append(ingredient)
    
    stop_words = {'что', 'то', 'это', 'для', 'как', 'или', 'и', 'овощами', 'сыром', 'курицей', 'лука', 'блюдо'}
    
    cleaned_ingredients = []
    for ing in include_ingredients:
        ing = ing.rstrip(' и')
        if (ing and len(ing) > 2 and 
            ing not in stop_words and 
            not any(sw in ing for sw in stop_words) and
            not ing.endswith(' и')):
            cleaned_ingredients.append(ing)
    
    include_ingredients = cleaned_ingredients
    
    seen = set()
    unique_ingredients = []
    for ing in include_ingredients:
        is_duplicate = False
        for existing in unique_ingredients:
            if (ing in existing and len(ing) < len(existing)) or (existing in ing and len(existing) < len(ing)):
                is_duplicate = True
                break
            if abs(len(ing) - len(existing)) <= 2 and (ing.startswith(existing[:3]) or existing.startswith(ing[:3])):
                if len(existing) < len(ing):
                    unique_ingredients.remove(existing)
                    unique_ingredients.append(ing)
                is_duplicate = True
                break
        
        if not is_duplicate and ing not in seen:
            unique_ingredients.append(ing)
            seen.add(ing)
    
    include_ingredients = unique_ingredients
    
    exclude_ingredients = [
        ing for ing in exclude_ingredients 
        if ing and len(ing) > 2 and ing not in stop_words
    ]
    exclude_ingredients = list(set(exclude_ingredients))
    
    dish_type = None
    if any(word in query_lower for word in ['сладкое', 'десерт', 'торт', 'пирог', 'кекс', 'печенье', 'мороженое', 'крем']):
        dish_type = 'сладкое'
    elif any(word in query_lower for word in ['вегетарианское', 'веган', 'вегетарианский']):
        dish_type = 'вегетарианское'
    elif any(word in query_lower for word in ['суп', 'борщ', 'щи']):
        dish_type = 'суп'
    elif any(word in query_lower for word in ['салат']):
        dish_type = 'салат'
    
    original_query = query
    original_query = re.sub(r',?\s*но\s+без\s+[а-яё]+', '', original_query, flags=re.IGNORECASE)
    original_query = re.sub(r',?\s*без\s+[а-яё]+', '', original_query, flags=re.IGNORECASE)
    original_query = re.sub(r'\s+', ' ', original_query).strip()
    
    if not original_query or len(original_query) < 5:
        if dish_type:
            original_query = dish_type
        else:
            original_query = query
    
    return {
        'include_ingredients': include_ingredients,
        'exclude_ingredients': exclude_ingredients,
        'dish_type': dish_type,
        'cooking_time': None,
        'original_query': original_query
    }


def filter_recipes_by_metadata(dataset, chunk_metadata: List[dict], 
                               metadata: Dict) -> List[int]:
    filtered_chunk_indices = []
    
    include_ingredients = [ing.lower().strip() for ing in metadata.get('include_ingredients', []) if ing and ing.strip()]
    exclude_ingredients = [ing.lower().strip() for ing in metadata.get('exclude_ingredients', []) if ing and ing.strip()]
    dish_type = metadata.get('dish_type', '').lower().strip() if metadata.get('dish_type') else None
    
    print(f"Фильтрация: включить={include_ingredients}, исключить={exclude_ingredients}, тип={dish_type}")
    
    if not include_ingredients and not exclude_ingredients and not dish_type:
        print("Нет критериев фильтрации, возвращаем все рецепты")
        return list(range(len(chunk_metadata)))
    
    checked_recipes = {}
    
    for idx, chunk_meta in enumerate(chunk_metadata):
        recipe_idx = chunk_meta['recipe_idx']
        
        if recipe_idx not in checked_recipes:
            recipe = dataset[recipe_idx]
            
            ingredients_str = str(recipe['ingredients']).lower()
            recipe_name = recipe['name'].lower()
            recipe_text = recipe['text'].lower()
            
            has_excluded = False
            if exclude_ingredients:
                for exc_ing in exclude_ingredients:
                    exc_base = exc_ing.rstrip('аяуюоеыйий')
                    if (exc_ing in ingredients_str or exc_ing in recipe_name or 
                        exc_ing in recipe_text[:500] or
                        (exc_base and (exc_base in ingredients_str or exc_base in recipe_name))):
                        has_excluded = True
                        break
            
            if has_excluded:
                checked_recipes[recipe_idx] = False
                continue
            
            has_all_required = True
            if include_ingredients:
                for inc_ing in include_ingredients:
                    found = False
                    inc_base = inc_ing.rstrip('аяуюоеыйий')
                    
                    if (inc_ing in ingredients_str or inc_ing in recipe_name or 
                        inc_ing in recipe_text[:500]):
                        found = True
                    elif inc_base and len(inc_base) > 3:
                        if (inc_base in ingredients_str or inc_base in recipe_name or
                            inc_base in recipe_text[:500]):
                            found = True
                    elif inc_ing == 'клубника' or inc_ing == 'клубник':
                        if 'клубник' in ingredients_str or 'клубник' in recipe_name:
                            found = True
                    elif inc_ing == 'овощи' or inc_ing == 'овощ':
                        veg_keywords = ['овощ', 'капуст', 'морков', 'помидор', 'огурец', 'перец', 'баклажан']
                        if any(keyword in ingredients_str for keyword in veg_keywords):
                            found = True
                    
                    if not found:
                        has_all_required = False
                        break
            
            if not has_all_required:
                checked_recipes[recipe_idx] = False
                continue
            
            if dish_type:
                if dish_type == 'сладкое':
                    sweet_keywords = ['сладкое', 'десерт', 'торт', 'пирог', 'кекс', 'печенье', 
                                    'мороженое', 'крем', 'конфеты', 'варенье']
                    if not any(keyword in recipe_name or keyword in recipe_text[:500] 
                              for keyword in sweet_keywords):
                        checked_recipes[recipe_idx] = False
                        continue
                elif dish_type == 'вегетарианское':
                    meat_keywords = ['мясо', 'курица', 'говядина', 'свинина', 'рыба', 
                                   'колбаса', 'ветчина', 'фарш', 'куриц', 'мясн']
                    if any(keyword in ingredients_str for keyword in meat_keywords):
                        checked_recipes[recipe_idx] = False
                        continue
                    if 'овощ' in include_ingredients:
                        veg_keywords = ['овощ', 'капуст', 'морков', 'помидор', 'огурец', 'перец']
                        if not any(keyword in ingredients_str for keyword in veg_keywords):
                            checked_recipes[recipe_idx] = False
                            continue
            
            checked_recipes[recipe_idx] = True
        
        if checked_recipes.get(recipe_idx, False):
            filtered_chunk_indices.append(idx)
    
    return filtered_chunk_indices


def generate_rag_answer_with_selfquery(query: str, vector_db: LSHVectorDB, 
                                      chunk_metadata: List[dict],
                                      dataset,
                                      embedding_model=None, embedding_tokenizer=None, device=None,
                                      generation_model=None, generation_tokenizer=None,
                                      use_selfquery: bool = True,
                                      top_k: int = 5, **kwargs) -> tuple:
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
    
    if use_selfquery:
        print("Извлечение метаданных из запроса...")
        extracted_metadata = extract_metadata_from_query(query=query)
        
        print(f"Извлеченные метаданные:")
        print(f"  Включить ингредиенты: {extracted_metadata['include_ingredients']}")
        print(f"  Исключить ингредиенты: {extracted_metadata['exclude_ingredients']}")
        print(f"  Тип блюда: {extracted_metadata['dish_type']}")
        print(f"  Очищенный запрос: {extracted_metadata['original_query']}")
        
        filtered_indices = filter_recipes_by_metadata(
            dataset=dataset,
            chunk_metadata=chunk_metadata,
            metadata=extracted_metadata
        )
        
        print(f"Отфильтровано: {len(filtered_indices)} кусков из {len(chunk_metadata)}")
        
        if len(filtered_indices) == 0:
            print("ВНИМАНИЕ: После фильтрации не осталось рецептов. Используем весь датасет.")
            filtered_indices_set = None
            use_selfquery = False
        else:
            filtered_indices_set = set(filtered_indices)
    else:
        extracted_metadata = None
        filtered_indices_set = None
    
    from embeddings import get_embeddings
    search_query = extracted_metadata['original_query'] if extracted_metadata and extracted_metadata.get('original_query') else query
    query_embedding = get_embeddings([search_query], embedding_model, embedding_tokenizer, device, batch_size=1)[0]
    
    if use_selfquery and filtered_indices_set:
        search_results = vector_db.search(query_embedding, top_k=min(top_k * 30, len(chunk_metadata)))
        
        filtered_results = [(idx, sim) for idx, sim in search_results if idx in filtered_indices_set]
        
        if len(filtered_results) >= top_k:
            search_results = filtered_results[:top_k]
            print(f"Использовано {len(search_results)} отфильтрованных результатов из {len(search_results)} найденных")
        elif len(filtered_results) > 0:
            search_results = filtered_results
            print(f"Использовано {len(search_results)} отфильтрованных результатов (меньше чем запрошено)")
        else:
            print("Отфильтрованных результатов в топе нет, ищем напрямую в отфильтрованном подмножестве...")
            
            filtered_embeddings = []
            filtered_chunk_indices_list = []
            
            for chunk_idx in filtered_indices:
                if chunk_idx < len(vector_db.vectors):
                    filtered_embeddings.append(vector_db.vectors[chunk_idx])
                    filtered_chunk_indices_list.append(chunk_idx)
            
            if len(filtered_embeddings) > 0:
                filtered_embeddings = np.array(filtered_embeddings)
                similarities = np.dot(filtered_embeddings, query_embedding)
                sorted_indices = np.argsort(similarities)[::-1][:top_k]
                search_results = [(filtered_chunk_indices_list[i], float(similarities[i])) 
                                 for i in sorted_indices]
                print(f"Найдено {len(search_results)} результатов в отфильтрованном подмножестве")
            else:
                search_results = search_results[:top_k]
                print(f"ВНИМАНИЕ: Не удалось найти в отфильтрованном подмножестве, используем {len(search_results)} неотфильтрованных")
    else:
        search_results = vector_db.search(query_embedding, top_k=top_k)
    
    if not search_results:
        return "Извините, не удалось найти релевантную информацию.", [], extracted_metadata
    
    context_parts = []
    sources_info = []
    total_length = 0
    seen_recipes = set()
    
    for chunk_idx, similarity in search_results:
        metadata_item = chunk_metadata[chunk_idx]
        recipe_idx = metadata_item['recipe_idx']
        
        if recipe_idx in seen_recipes:
            continue
        
        recipe_name = metadata_item['recipe_name']
        ingredients = metadata_item['ingredients']
        chunk_text = metadata_item['chunk_text']
        
        recipe_info = f"""Рецепт: {recipe_name}
Ингредиенты: {ingredients}
Описание: {chunk_text}"""
        
        recipe_length = len(recipe_info)
        if total_length + recipe_length > 2000 and context_parts:
            break
        
        context_parts.append(recipe_info)
        sources_info.append({
            'source': 'database',
            'recipe_name': recipe_name,
            'similarity': float(similarity),
            'filtered': chunk_idx in filtered_indices_set if filtered_indices_set else False
        })
        seen_recipes.add(recipe_idx)
        total_length += recipe_length
    
    if not context_parts:
        return "Извините, не удалось найти релевантную информацию.", sources_info, extracted_metadata
    
    context = "\n\n".join(context_parts)
    
    prompt = f"""Ты кулинарный ассистент. Отвечай на вопросы используя информацию из предоставленных рецептов.

ВАЖНО:
- Используй ТОЛЬКО информацию из предоставленных рецептов
- Не придумывай факты
- Отвечай кратко и по делу

Рецепты:
{context}

Вопрос пользователя: {query}

Ответ:"""
    
    messages = [{"role": "user", "content": prompt}]
    text = generation_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = generation_tokenizer(text, return_tensors="pt")
    device_gen = next(generation_model.parameters()).device
    inputs = {k: v.to(device_gen) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = generation_model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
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
    
    return answer, sources_info, extracted_metadata

