import numpy as np
import torch
import pickle
import json
from typing import List
from tqdm import tqdm


def get_embeddings(texts: List[str], embedding_model=None, embedding_tokenizer=None, device=None, batch_size: int = 32) -> np.ndarray:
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
    
    if embedding_model is None or embedding_tokenizer is None:
        raise ValueError("embedding_model и embedding_tokenizer должны быть переданы или определены глобально")
    
    all_embeddings = []
    prefixed_texts = [f"passage: {text}" for text in texts]
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Векторизация"):
        batch_texts = prefixed_texts[i:i+batch_size]
        
        inputs = embedding_tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = embedding_model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)
            embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
        
        all_embeddings.append(embeddings.cpu().numpy())
    
    return np.vstack(all_embeddings)


def load_vector_db(save_dir: str = "vector_db"):
    from lsh_vector_db import LSHVectorDB
    
    with open(f"{save_dir}/lsh_db.pkl", "rb") as f:
        db_data = pickle.load(f)
    
    vector_db = LSHVectorDB(
        L=db_data['L'],
        k=db_data['k'],
        d=db_data['d'],
        seed=db_data['seed']
    )
    vector_db.hash_tables = db_data['hash_tables']
    vector_db.normal_vectors = db_data['normal_vectors']
    vector_db.vectors = db_data['vectors']
    
    with open(f"{save_dir}/metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    
    vector_db.metadata = metadata
    
    return vector_db, metadata

