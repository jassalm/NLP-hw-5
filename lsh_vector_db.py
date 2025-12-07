import numpy as np
from collections import defaultdict
from typing import List, Tuple, Optional


class LSHVectorDB:
    def __init__(self, L: int = 15, k: int = 12, d: int = 1024, seed: int = 42):
        self.L = L
        self.k = k
        self.d = d
        self.seed = seed
        
        np.random.seed(seed)
        
        self.hash_tables = []
        self.normal_vectors = []
        
        for _ in range(L):
            normals = np.random.randn(k, d)
            normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
            self.normal_vectors.append(normals)
            self.hash_tables.append(defaultdict(list))
        
        self.vectors = []
        self.metadata = []
        
    def _compute_hash(self, vector: np.ndarray, table_idx: int) -> str:
        normals = self.normal_vectors[table_idx]
        hash_bits = (np.dot(normals, vector) >= 0).astype(int)
        return ''.join(hash_bits.astype(str))
    
    def add_vector(self, vector: np.ndarray, metadata: Optional[dict] = None):
        vector = np.array(vector, dtype=np.float32)
        if vector.shape[0] != self.d:
            raise ValueError(f"Вектор должен быть размерности {self.d}, получен {vector.shape[0]}")
        
        vector = vector / np.linalg.norm(vector)
        
        vector_idx = len(self.vectors)
        self.vectors.append(vector)
        self.metadata.append(metadata)
        
        for table_idx in range(self.L):
            hash_key = self._compute_hash(vector, table_idx)
            self.hash_tables[table_idx][hash_key].append(vector_idx)
    
    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        query_vector = np.array(query_vector, dtype=np.float32)
        if query_vector.shape[0] != self.d:
            raise ValueError(f"Вектор запроса должен быть размерности {self.d}")
        
        query_vector = query_vector / np.linalg.norm(query_vector)
        
        candidate_indices = set()
        
        for table_idx in range(self.L):
            hash_key = self._compute_hash(query_vector, table_idx)
            if hash_key in self.hash_tables[table_idx]:
                candidate_indices.update(self.hash_tables[table_idx][hash_key])
        
        if len(candidate_indices) == 0:
            return []
        
        candidates = list(candidate_indices)
        candidate_vectors = np.array([self.vectors[i] for i in candidates])
        
        similarities = np.dot(candidate_vectors, query_vector)
        
        sorted_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = [(candidates[i], float(similarities[i])) for i in sorted_indices]
        return results

