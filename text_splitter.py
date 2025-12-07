from typing import List


class RecursiveTextSplitter:
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 256):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", " ", ""]
        
    def _split_by_separator(self, text: str, separator: str) -> List[str]:
        if separator == "":
            return list(text)
        return text.split(separator)
    
    def _count_words(self, text: str) -> int:
        return len(text.split())
    
    def _split_text_recursive(self, text: str, separators: List[str], 
                              current_chunks: List[str] = None) -> List[str]:
        if current_chunks is None:
            current_chunks = []
        
        if not separators:
            if text.strip():
                current_chunks.append(text.strip())
            return current_chunks
        
        separator = separators[0]
        remaining_separators = separators[1:]
        splits = self._split_by_separator(text, separator)
        
        good_splits = []
        current_split = ""
        
        for split in splits:
            if separator != "":
                test_text = current_split + split + (separator if split != splits[-1] else "")
            else:
                test_text = current_split + split
            
            word_count = self._count_words(test_text) if separator != "" else len(test_text)
            
            if word_count <= self.chunk_size:
                current_split = test_text
            else:
                if current_split.strip():
                    good_splits.append(current_split.strip())
                
                if self._count_words(split) > self.chunk_size if separator != "" else len(split) > self.chunk_size:
                    sub_chunks = self._split_text_recursive(split, remaining_separators, [])
                    good_splits.extend(sub_chunks)
                    current_split = ""
                else:
                    current_split = split + (separator if separator != "" else "")
        
        if current_split.strip():
            good_splits.append(current_split.strip())
        
        needs_overlap = separator in [" ", ""]
        
        if needs_overlap and len(good_splits) > 1:
            final_chunks = []
            for i, chunk in enumerate(good_splits):
                if i == 0:
                    final_chunks.append(chunk)
                else:
                    prev_chunk = good_splits[i-1]
                    prev_words = prev_chunk.split() if separator == " " else list(prev_chunk)
                    overlap_size = min(self.chunk_overlap, len(prev_words))
                    
                    if separator == " ":
                        overlap_text = " ".join(prev_words[-overlap_size:])
                        new_chunk = overlap_text + " " + chunk if overlap_text else chunk
                    else:
                        overlap_text = "".join(prev_words[-overlap_size:])
                        new_chunk = overlap_text + chunk if overlap_text else chunk
                    
                    final_chunks.append(new_chunk)
            
            return final_chunks
        
        return good_splits
    
    def split_text(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []
        
        chunks = self._split_text_recursive(text, self.separators.copy())
        final_chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
        
        return final_chunks

