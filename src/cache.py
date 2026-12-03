import hashlib
import json

from redis import Redis


class ResponseCache:

    def __init__(self):

        self.redis = Redis(
            host="localhost",
            port=6379,
            decode_responses=True,
            socket_connect_timeout=1,
            socket_timeout=1
        )

    def make_key(
            self,
            question,
            scope,
            source,
            index_version,
            pipeline_version
    ):

        data = {
            "question": question.strip(),
            "scope": scope,
            "source": source,
            "index_version": index_version,
            "pipeline_version": pipeline_version
        }

        serialized = json.dumps(
            data,
            sort_keys=True
        )

        digest = hashlib.sha256(
            serialized.encode()
        ).hexdigest()

        return f"rage:response:{digest}"

    def get(self, key):

        value = self.redis.get(key)

        return json.loads(value) if value else None

    def set(self, key, value, ttl=3600):

        self.redis.setex(
            key,
            ttl,
            json.dumps(value)
        )