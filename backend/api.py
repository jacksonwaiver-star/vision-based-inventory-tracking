"""Local HTTP API for the camera/classifier pipeline and eventual phone app."""

from contextlib import asynccontextmanager
import os
from typing import Literal

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .database import DEFAULT_DB_PATH, SQLiteInventoryStore
from .inventory import InventoryService
from .models import Action, BinName, Conflict, InventoryError, NotFound, ReviewRequired, ShirtStatus


class StrictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ShirtRequest(StrictRequest):
    shirt_id: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=200)
    status: ShirtStatus


class MovementRequest(StrictRequest):
    event_id: str = Field(min_length=1, max_length=256)
    shirt_id: str = Field(min_length=1, max_length=128)
    bin_name: BinName
    action: Action
    source: str | None = Field(default=None, max_length=512)


class PredictionRequest(StrictRequest):
    event_id: str = Field(min_length=1, max_length=256)
    predicted_class: str = Field(min_length=1, max_length=128)
    probability: float = Field(ge=0, le=1, allow_inf_nan=False, strict=True)
    bin_name: BinName
    action: Action
    source: str = Field(min_length=1, max_length=512)
    status: Literal["classified"] = "classified"
    confirmed: bool = Field(default=False, strict=True)


def create_app(store=None, *, allow_auto_predictions=False, min_confidence=0.90):
    if store is None:
        store = SQLiteInventoryStore(DEFAULT_DB_PATH)
    service = InventoryService(
        store, allow_auto_predictions=allow_auto_predictions, min_confidence=min_confidence,
    )

    @asynccontextmanager
    async def lifespan(app):
        store.initialize()
        yield

    app = FastAPI(title="Laundry Inventory", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(InventoryError)
    async def inventory_error(request: Request, error: InventoryError):
        if isinstance(error, NotFound):
            status = 404
        elif isinstance(error, (Conflict, ReviewRequired)):
            status = 409
        else:
            status = 422
        return JSONResponse(status_code=status, content={"detail": str(error)})

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/shirts", status_code=201)
    def register_shirt(request: ShirtRequest):
        return service.register_shirt(**request.model_dump())

    @app.get("/shirts")
    def list_shirts():
        return service.list_shirts()

    @app.get("/shirts/{shirt_id}")
    def get_shirt(shirt_id: str):
        return service.get_shirt(shirt_id)

    @app.get("/inventory/summary")
    def inventory_summary():
        return service.summary()

    @app.post("/movements")
    def movement(request: MovementRequest):
        return service.record_movement(**request.model_dump())

    @app.post("/predictions")
    def prediction(request: PredictionRequest):
        return service.record_prediction(**request.model_dump(exclude={"status"}))

    @app.get("/events")
    def events(shirt_id: str | None = None, limit: int = Query(100, ge=1, le=500)):
        return service.list_events(shirt_id, limit)

    return app


# Local-only configuration; importing the module doesn't create a database.
app = create_app(
    SQLiteInventoryStore(os.environ.get("INVENTORY_DB_PATH", str(DEFAULT_DB_PATH))),
    allow_auto_predictions=os.environ.get("INVENTORY_AUTO_APPLY_PREDICTIONS") == "1",
    min_confidence=float(os.environ.get("INVENTORY_MIN_CONFIDENCE", "0.90")),
)
