from pydantic import BaseModel, Field


class ResearchBudget(BaseModel):
    max_supervisor_iterations: int = Field(default=3, ge=1, le=10)
    max_concurrent_research_units: int = Field(default=3, ge=1, le=10)
    max_tool_calls_per_researcher: int = Field(default=6, ge=1, le=30)
    max_search_queries: int = Field(default=12, ge=1, le=100)
    max_selected_sources: int = Field(default=8, ge=1, le=30)
    supervisor_iterations: int = 0
    tool_calls: int = 0
    search_queries: int = 0

    def supervisor_exhausted(self) -> bool:
        return self.supervisor_iterations >= self.max_supervisor_iterations

    def researcher_exhausted(self, tool_calls: int) -> bool:
        return tool_calls >= self.max_tool_calls_per_researcher
