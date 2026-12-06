"""Mount workshop inventory, bench trials, stock handoff and shift dispatch."""
from fastapi import APIRouter
from domain import (
    handoff_routes, inventory_routes, model_routes, session_routes, shift_routes, tone_routes,
)

router = APIRouter()
for section in (
    inventory_routes, session_routes, tone_routes, model_routes, handoff_routes, shift_routes,
):
    router.include_router(section.router)
