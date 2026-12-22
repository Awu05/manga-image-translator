import pickle
from typing import Any, Mapping, Optional, Callable

import aiohttp
from fastapi import HTTPException

from manga_translator.mode.share import restricted_loads

NotifyType = Optional[Callable[[int, Optional[bytes]], None]]

# A batch can run for many minutes, so only connecting to the worker is time-limited (aiohttp's default is 5 minutes in total).
WORKER_TIMEOUT = aiohttp.ClientTimeout(total=None, sock_connect=30)

async def fetch_data_stream(url, attributes: Mapping[str, Any], sender: NotifyType, headers: Mapping[str, str] = {}):
    """`attributes` become the keyword arguments of the MangaTranslator method the worker runs."""
    data = pickle.dumps(dict(attributes))

    async with aiohttp.ClientSession(timeout=WORKER_TIMEOUT) as session:
        async with session.post(url, data=data, headers=headers) as response:
            if response.status == 200:
                await process_stream(response, sender)
            else:
                raise HTTPException(response.status, detail=await response.text())

async def fetch_data(url, attributes: Mapping[str, Any], headers: Mapping[str, str] = {}):
    """`attributes` become the keyword arguments of the MangaTranslator method the worker runs."""
    data = pickle.dumps(dict(attributes))

    async with aiohttp.ClientSession(timeout=WORKER_TIMEOUT) as session:
        async with session.post(url, data=data, headers=headers) as response:
            if response.status == 200:
                try:
                    return restricted_loads(await response.read())
                except Exception as e:
                    raise HTTPException(502, detail=f'Invalid response from upstream: {str(e)}')
            else:
                raise HTTPException(response.status, detail=await response.text())

async def process_stream(response, sender: NotifyType):
    buffer = b''

    async for chunk in response.content.iter_any():
        if chunk:
            buffer += chunk
            buffer = handle_buffer(buffer, sender)



def handle_buffer(buffer, sender: NotifyType):
    while len(buffer) >= 5:
        status, expected_size = extract_header(buffer)

        if len(buffer) >= 5 + expected_size:
            data = buffer[5:5 + expected_size]
            sender(status, data)
            buffer = buffer[5 + expected_size:]
        else:
            break
    return buffer


def extract_header(buffer):
    """Extract the status and expected size from the buffer."""
    status = int.from_bytes(buffer[0:1], byteorder='big')
    expected_size = int.from_bytes(buffer[1:5], byteorder='big')
    return status, expected_size

