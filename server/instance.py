from asyncio import Event, Lock
from typing import List, Optional

from PIL import Image
from pydantic import BaseModel

from manga_translator import Config
from server.sent_data_internal import fetch_data_stream, NotifyType, fetch_data

class ExecutorInstance(BaseModel):
    ip: str
    port: int
    busy: bool = False
    nonce: Optional[str] = None

    def free_executor(self):
        self.busy = False

    def _headers(self) -> dict:
        return {"X-Nonce": self.nonce} if self.nonce else {}

    def _url(self, endpoint: str) -> str:
        return "http://"+self.ip+":"+str(self.port)+endpoint

    async def sent(self, image: Image.Image, config: Config):
        return await fetch_data(self._url("/simple_execute/translate"), {"image": image, "config": config}, self._headers())

    async def sent_stream(self, image: Image.Image, config: Config, sender: NotifyType):
        await fetch_data_stream(self._url("/execute/translate"), {"image": image, "config": config}, sender, self._headers())

    async def sent_batch(self, images: List[Image.Image], config: Config, batch_size: int):
        attributes = {
            "images_with_configs": [(image, config) for image in images],
            "batch_size": batch_size,
        }
        return await fetch_data(self._url("/simple_execute/translate_batch"), attributes, self._headers())

class Executors:
    def __init__(self):
        self.list: List[ExecutorInstance] = []
        self.lock: Lock = Lock()
        self.event = Event()

    def register(self, instance: ExecutorInstance):
        self.list.append(instance)

    def free_executors(self) -> int:
        return len([item for item in self.list if not item.busy])

    async def _find_instance(self):
        while True:
            instance = next((x for x in self.list if x.busy == False), None)
            if instance is not None:
                return instance
            #todo: cricial error: warn should never happen
            await self.event.wait()

    async def find_executor(self) -> ExecutorInstance:
        async with self.lock:  # Using async with for lock management
            instance = await self._find_instance()
            instance.busy = True
            return instance

    async def free_executor(self, instance: ExecutorInstance):
        from server.myqueue import task_queue
        instance.free_executor()
        self.event.set()
        self.event.clear()
        await task_queue.update_event()

executor_instances: Executors = Executors()
