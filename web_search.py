import time
import requests
import numpy as np
from bs4 import BeautifulSoup
from typing import List
from lsh_vector_db import LSHVectorDB


def search_web(query: str, max_results: int = 10, min_relevance: float = 0.7,
               embedding_model=None, embedding_tokenizer=None, device=None) -> List[dict]:
    print(f"Поиск в интернете: '{query}'...")
    
    try:
        from duckduckgo_search import DDGS
        
        with DDGS() as ddgs:
            search_results = list(ddgs.text(query, max_results=max_results * 2))
    except ImportError:
        search_results = []
        return []
  
    if not search_results:
        print("Не найдено результатов в поисковике")
        return []
    
    print(f"Найдено {len(search_results)} результатов в поисковике")
    
    web_texts = []
    
    for result in search_results[:max_results * 2]:
        url = result.get('href', '')
        title = result.get('title', '')
        snippet = result.get('body', '')
        
        if not url:
            continue
        
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=5)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            text = ' '.join(chunk for chunk in chunks if chunk)
            
            if len(text) > 2000:
                text = text[:2000] + "..."
            
            full_text = f"{title}\n{snippet}\n{text}"
            
            web_texts.append({
                'text': full_text,
                'url': url,
                'title': title
            })
            
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Ошибка при загрузке {url}: {e}")
            continue
    
    if not web_texts:
        print("Не удалось извлечь текст со страниц")
        return []
    
    print(f"Извлечено {len(web_texts)} текстов со страниц")
    
    if embedding_model is not None and embedding_tokenizer is not None and device is not None:
        from embeddings import get_embeddings
        print("Проверка релевантности найденных текстов...")
        
        web_texts_list = [item['text'] for item in web_texts]
        web_embeddings = get_embeddings(web_texts_list, embedding_model, embedding_tokenizer, device, batch_size=8)
        query_embedding = get_embeddings([query], embedding_model, embedding_tokenizer, device, batch_size=1)[0]
        
        similarities = np.dot(web_embeddings, query_embedding)
        
        relevant_texts = []
        for i, (text_item, similarity) in enumerate(zip(web_texts, similarities)):
            if similarity >= min_relevance:
                text_item['relevance'] = float(similarity)
                relevant_texts.append(text_item)
        
        relevant_texts.sort(key=lambda x: x['relevance'], reverse=True)
        
        print(f"Найдено {len(relevant_texts)} релевантных текстов (релевантность >= {min_relevance})")
        
        return relevant_texts[:max_results]
    else:
        return web_texts[:max_results]


def generate_rag_answer_with_web(query: str, vector_db: LSHVectorDB, chunk_metadata: List[dict],
                                 embedding_model=None, embedding_tokenizer=None, device=None,
                                 generation_model=None, generation_tokenizer=None,
                                 top_k: int = 5, min_relevance: float = 0.7,
                                 use_web: bool = True, max_context_length: int = 2000,
                                 temperature: float = 0.7, top_p: float = 0.9,
                                 max_new_tokens: int = 512) -> tuple:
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
    from embeddings import get_embeddings
    import torch
    
    query_embedding = get_embeddings([query], embedding_model, embedding_tokenizer, device, batch_size=1)[0]
    search_results = vector_db.search(query_embedding, top_k=top_k * 2)
    
    db_results = [(idx, sim) for idx, sim in search_results if sim >= min_relevance]
    
    web_results = []
    if use_web and len(db_results) < top_k:
        print(f"\nНедостаточно релевантных результатов в БД ({len(db_results)}/{top_k}), ищем в интернете...")
        web_results = search_web(
            query=query,
            max_results=top_k - len(db_results),
            min_relevance=min_relevance,
            embedding_model=embedding_model,
            embedding_tokenizer=embedding_tokenizer,
            device=device
        )
    
    context_parts = []
    sources_info = []
    total_length = 0
    seen_recipes = set()
    
    for chunk_idx, similarity in db_results[:top_k]:
        metadata = chunk_metadata[chunk_idx]
        recipe_idx = metadata['recipe_idx']
        
        if recipe_idx in seen_recipes:
            continue
        
        recipe_name = metadata['recipe_name']
        ingredients = metadata['ingredients']
        chunk_text = metadata['chunk_text']
        
        recipe_info = f"""Рецепт из базы данных: {recipe_name}
Ингредиенты: {ingredients}
Описание: {chunk_text}"""
        
        recipe_length = len(recipe_info)
        if total_length + recipe_length > max_context_length and context_parts:
            break
        
        context_parts.append(recipe_info)
        sources_info.append({
            'source': 'database',
            'recipe_name': recipe_name,
            'similarity': float(similarity)
        })
        seen_recipes.add(recipe_idx)
        total_length += recipe_length
    
    for web_item in web_results:
        web_text = web_item['text']
        web_url = web_item.get('url', 'Неизвестный источник')
        web_relevance = web_item.get('relevance', 0.0)
        
        web_info = f"""Информация из интернета:
{web_text}"""
        
        web_length = len(web_info)
        if total_length + web_length > max_context_length and context_parts:
            break
        
        context_parts.append(web_info)
        sources_info.append({
            'source': 'web',
            'url': web_url,
            'relevance': float(web_relevance)
        })
        total_length += web_length
    
    if not context_parts:
        return "Извините, не удалось найти релевантную информацию.", sources_info
    
    context = "\n\n".join(context_parts)
    
    prompt = f"""Ты кулинарный ассистент. Твоя задача - отвечать на вопросы о рецептах, используя информацию из предоставленных ниже источников.

ВАЖНО:
- Используй информацию из предоставленных источников
- Если информация из интернета, можешь использовать её, но будь осторожен с фактами
- Не придумывай факты, которых нет в источниках
- Если информации недостаточно, честно скажи об этом
- Отвечай кратко и по делу

Источники информации:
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
    
    return answer, sources_info

