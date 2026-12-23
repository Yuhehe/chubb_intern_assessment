"""The industry labels used in our master data."""

from enum import StrEnum


class Industry(StrEnum):
    CONSTRUCTION = "Construction"
    FINANCIAL_SERVICES = "Financial Services"
    FOOD_SERVICE = "Food & Beverage Service"
    FOOD_MANUFACTURING = "Food Manufacturing"
    HEALTHCARE = "Healthcare Services"
    IT_SOFTWARE = "IT & Software Services"
    LOGISTICS = "Logistics & Transport"
    RETAIL = "Retail Trade"
    OTHER = "Other"
