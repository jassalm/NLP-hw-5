import torch
from typing import List
from lsh_vector_db import LSHVectorDB


class ConversationHistory:
    def __init__(self):
        self.history = []
    
    def add_exchange(self, question: str, answer: str):
        self.history.append((question, answer))
    
    def get_recent(self, n: int = 3) -> List[tuple]:
        return self.history[-n:] if len(self.history) > n else self.history
    
    def clear(self):
        self.history = []
    
    def __len__(self):
        return len(self.history)


def reformulate_query(query: str, history: ConversationHistory,
                     model=None, tokenizer=None, max_history: int = 3) -> str:
    import inspect
    frame = inspect.currentframe().f_back
    globals_dict = frame.f_globals
    
    if model is None:
        model = globals_dict.get('model')
    if tokenizer is None:
        tokenizer = globals_dict.get('tokenizer')
    
    if model is None or tokenizer is None:
        raise ValueError("model и tokenizer должны быть переданы или определены глобально")
    
    if len(history) == 0:
        return query
    
    recent_history = history.get_recent(max_history)
    
    history_context = ""
    for i, (prev_q, prev_a) in enumerate(recent_history, 1):
        short_answer = prev_a[:100] + "..." if len(prev_a) > 100 else prev_a
        history_context += f"Вопрос {i}: {prev_q}\nОтвет {i}: {short_answer}\n\n"
    
    reformulate_prompt = f"""Ты помощник, который переформулирует вопросы с учетом контекста предыдущего общения.

История предыдущего общения:
{history_context}

Текущий вопрос пользователя: {query}

Твоя задача: переформулировать текущий вопрос так, чтобы он был полным и самодостаточным, включая контекст из предыдущего общения.

ПРАВИЛА:
1. Если вопрос уже полный и не требует контекста, верни его как есть
2. Если вопрос ссылается на предыдущий (например, "у него", "это", "такой"), замени ссылки на конкретные слова из истории
3. Сохрани смысл и стиль вопроса
4. Верни ТОЛЬКО переформулированный вопрос, без дополнительных слов

Переформулированный вопрос:"""
    
    messages = [{"role": "user", "content": reformulate_prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt")
    
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,
            temperature=0.3,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    reformulated = None
    
    if "Переформулированный вопрос:" in generated_text:
        reformulated = generated_text.split("Переформулированный вопрос:")[-1].strip()
    elif text in generated_text:
        reformulated = generated_text[len(text):].strip()
    elif "assistant" in generated_text.lower():
        parts = generated_text.lower().split("assistant")
        if len(parts) > 1:
            reformulated = generated_text.split("assistant")[-1].strip()
    
    if reformulated:
        reformulated = reformulated.split("\n")[0].strip()
        reformulated = reformulated.strip('"').strip("'")
        prefixes_to_remove = ["Вопрос:", "Ответ:", "Переформулированный вопрос:", "assistant"]
        for prefix in prefixes_to_remove:
            if reformulated.lower().startswith(prefix.lower()):
                reformulated = reformulated[len(prefix):].strip()
        
        if len(reformulated) < 3:
            reformulated = None
    
    if not reformulated or reformulated.lower() in ["assistant", "null", "none", ""]:
        if len(recent_history) > 0:
            last_question, last_answer = recent_history[-1]
            if any(word in query.lower() for word in ["у него", "у неё", "у этого", "это", "такой", "такая"]):
                last_q_words = last_question.split()
                if len(last_q_words) >= 3:
                    context_words = " ".join(last_q_words[-3:])
                    reformulated = query.replace("у него", f"у {context_words}")
                    reformulated = reformulated.replace("у неё", f"у {context_words}")
                    reformulated = reformulated.replace("у этого", f"у {context_words}")
                    reformulated = reformulated.replace("это", context_words)
                    reformulated = reformulated.replace("такой", context_words)
                    reformulated = reformulated.replace("такая", context_words)
                else:
                    reformulated = query
            else:
                reformulated = query
        else:
            reformulated = query
    
    return reformulated if reformulated else query


def generate_rag_answer_with_history(query: str, history: ConversationHistory,
                                     vector_db: LSHVectorDB, chunk_metadata: List[dict],
                                     embedding_model=None, embedding_tokenizer=None, device=None,
                                     generation_model=None, generation_tokenizer=None,
                                     use_web: bool = True,
                                     reformulate: bool = True,
                                     **kwargs) -> tuple:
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
    
    actual_query = query
    if reformulate and len(history) > 0:
        print(f"Исходный запрос: {query}")
        try:
            reformulated_query = reformulate_query(
                query=query,
                history=history,
                model=generation_model,
                tokenizer=generation_tokenizer
            )
            
            if reformulated_query and reformulated_query.lower() not in ["assistant", "null", "none"]:
                if reformulated_query != query:
                    print(f"Переформулированный запрос: {reformulated_query}")
                    actual_query = reformulated_query
                else:
                    print("Запрос не требует переформулировки")
            else:
                print("Переформулировка не удалась, используем исходный запрос")
                actual_query = query
        except Exception as e:
            print(f"Ошибка при переформулировке: {e}, используем исходный запрос")
            actual_query = query
    else:
        actual_query = query
    
    try:
        from web_search import generate_rag_answer_with_web
        answer, sources = generate_rag_answer_with_web(
            query=actual_query,
            vector_db=vector_db,
            chunk_metadata=chunk_metadata,
            embedding_model=embedding_model,
            embedding_tokenizer=embedding_tokenizer,
            device=device,
            generation_model=generation_model,
            generation_tokenizer=generation_tokenizer,
            use_web=use_web,
            **kwargs
        )
    except Exception as e:
        print(f"Ошибка при генерации ответа: {e}")
        answer = f"Извините, произошла ошибка при генерации ответа: {str(e)}"
        sources = []
    
    history.add_exchange(query, answer)
    
    return answer, sources, actual_query

