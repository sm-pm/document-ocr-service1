import asyncio
from src.ocr.lean_paddle_wrapper import create_ocr_engine

async def main():
    engine = create_ocr_engine()
    ok = await engine.initialize()
    print('INITIALIZE_OK:', ok)
    try:
        print('MODEL_SOURCE:', engine.get_model_source())
    except Exception as e:
        print('MODEL_SOURCE_ERROR', e)
    await engine.cleanup()

if __name__ == '__main__':
    asyncio.run(main())
