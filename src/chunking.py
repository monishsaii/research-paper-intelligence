def chunk_pages(
        pages,
        tokenizer,
        chunk_size=200,
        overlap=40
):
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []
    stride = chunk_size - overlap

    for page in pages:

        encoded = tokenizer(
            page["text"],
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True
        )

        offsets = encoded["offset_mapping"]

        for start in range(0, len(offsets), stride):

            end = min(start + chunk_size, len(offsets))

            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]

            text = page["text"][char_start:char_end]

            chunks.append({
                "chunk_id": (
                    f"{page['source']}:"
                    f"{page['page']}:{start}"
                ),
                "source": page["source"],
                "page": page["page"],
                "text": text,
                "token_count": end - start
            })

            if end >= len(offsets):
                break

    return chunks