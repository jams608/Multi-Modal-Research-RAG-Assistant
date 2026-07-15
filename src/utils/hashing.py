import uuid

ARXIV_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def generate_id(arxiv_id: str) -> str:
    return str(uuid.uuid5(ARXIV_NAMESPACE, arxiv_id))
