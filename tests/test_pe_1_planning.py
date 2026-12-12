"""Крок 4.1: схеми планування Plan і ReplanDecision.

Planner і replanner відповідають через with_structured_output: модель заповнює саме ці схеми,
а Pydantic відкидає відповідь, що в них не влазить.
"""

import pytest
from pydantic import ValidationError

from planning import Plan, ReplanDecision


class TestPlan:
    def test_valid_plan(self):
        plan = Plan(goal="Помісячна виручка", steps=["Отримати виручку по місяцях", "Знайти аномалії"])
        assert plan.steps[1] == "Знайти аномалії"

    @pytest.mark.parametrize("missing", ["goal", "steps"])
    def test_both_fields_required(self, missing):
        fields = {"goal": "Мета", "steps": ["крок"]}
        del fields[missing]
        with pytest.raises(ValidationError):
            Plan(**fields)

    def test_empty_plan_is_allowed(self):
        """Порожній план — законна відповідь на запит не про продажі."""
        assert Plan(goal="Не про продажі", steps=[]).steps == []

    def test_fields_have_descriptions(self):
        """Описи полів модель бачить у схемі: без них вона вгадує, що писати."""
        properties = Plan.model_json_schema()["properties"]
        assert all(field.get("description") for field in properties.values())


class TestReplanDecision:
    @pytest.mark.parametrize("action", ["continue", "replan", "finish"])
    def test_three_actions(self, action):
        assert ReplanDecision(reasoning="чому", action=action).action == action

    def test_unknown_action_rejected(self):
        with pytest.raises(ValidationError):
            ReplanDecision(reasoning="чому", action="stop")

    def test_updated_steps_optional(self):
        assert ReplanDecision(reasoning="чому", action="continue").updated_steps is None

    def test_reasoning_comes_before_action(self):
        """Модель заповнює поля по порядку: спершу міркує, потім вирішує."""
        assert list(ReplanDecision.model_fields)[:2] == ["reasoning", "action"]

    def test_fields_have_descriptions(self):
        properties = ReplanDecision.model_json_schema()["properties"]
        assert all(field.get("description") for field in properties.values())
