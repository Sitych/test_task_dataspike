# python3.10
# requirements.txt
# beautifulsoup4
# lxml
# pydantic
# numpy
# pandas
# pydantic[email]
# spacy
# gliner


import logging
import re
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd
import requests
import spacy
import tqdm
from bs4 import BeautifulSoup
from gliner import GLiNER
from pydantic import BaseModel, EmailStr, Field, HttpUrl, ValidationError, field_validator
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

FSC_INVEST_FIRMS_URL = "https://www.fsc.bg/en/investment-avtivity/lists-of-supervised-entities/investment-firms/"
OUTPUT_FILE = "fsc_investment_firms_ner.csv"
REG_EXPS = {
    "email": re.compile(r"[\w\.-]+@[\w\.-]+\.\w+", re.IGNORECASE),
    "phones": re.compile(r"(?:tel|phone|telephone)[:\s]*([+\d\s\-\(\)]+)", re.IGNORECASE),
    "website": re.compile(r"WEB:\s*([^\s,<]+)", re.IGNORECASE),
    "postal_code": [
        re.compile(r"(?:^|,\s*)(\d{4})\s+[A-Za-z]", re.IGNORECASE),
        re.compile(r"\b(\d{4})\s+(?:[A-Za-z]+\s*)+,?", re.IGNORECASE),
        re.compile(r"BULGARIA\s*,?\s*(\d{4})\s*[A-Za-z]", re.IGNORECASE),
        re.compile(r"\b(\d{4})\b(?!\d)", re.IGNORECASE),
    ],
    "only_digits": re.compile(r"[^\d\\]", re.IGNORECASE),
    "del_symbols": re.compile(r"\xa0\s", re.IGNORECASE),
    "phone_number": re.compile(r"^\+\d{11,12}$"),
}


class CompanyContactInfo(BaseModel):
    company_name: str
    phones: list[str] = Field(default_factory=list)
    website: HttpUrl | None = None
    email: EmailStr | None = None
    street_address: str | None = None
    country: str | None = None
    city: str | None = None
    postal_code: str | None = Field(default=None, min_length=4, max_length=4)

    @field_validator("phones", mode="after")
    @classmethod
    def validate_phones(cls, values: list[str]) -> list[str]:
        for phone in values:
            if not REG_EXPS["phone_number"].match(phone):
                raise ValueError("Unvalid phone number")
        return values


class BaseNERModel(ABC):

    @abstractmethod
    def extract_entities(self, text: str) -> dict[str, Any]:
        pass

    @abstractmethod
    def get_supported_entities(self) -> list[str]:
        pass


class SpacyNERModel(BaseNERModel):

    def __init__(self, model_name: str = "en_core_web_lg"):
        try:
            self.nlp = spacy.load(model_name)
            logger.info(f"Loaded spaCy model: {model_name}")
        except OSError:
            logger.error(f"spaCy model {model_name} not found")
            raise

    def extract_entities(self, text: str) -> dict[str, Any]:
        if not text.strip():
            return {}

        doc = self.nlp(text.lower())
        entities = {}

        for ent in doc.ents:
            if ent.label_ in ["GPE", "LOC"]:
                if "city" not in entities:
                    entities["city"] = ent.text
                elif "country" not in entities and len(ent.text) > 3:
                    entities["country"] = ent.text
            elif ent.label_ == "FAC":
                entities["street_address"] = ent.text
            elif ent.label_ == "ORG" and "company" not in entities:
                entities["company"] = ent.text

        return entities

    def get_supported_entities(self) -> list[str]:
        return ["GPE", "LOC", "FAC", "ORG"]


class GlinerNERModel(BaseNERModel):

    def __init__(self, model_name: str = "urchade/gliner_multi-v2.1", device: str = "cpu"):
        try:
            self.model = GLiNER.from_pretrained(model_name, device=device)

            self.entity_labels = [
                "company name",
                "street address",
                "city",
                "country",
                "postal code",
                "phone number",
                "email",
                "website",
            ]

            logger.info(f"GLiNER model loaded: {model_name} on {device}")
            logger.info(f"Entity labels: {self.entity_labels}")

        except ImportError:
            logger.error("GLiNER not installed. Install with: pip install gliner")
            raise
        except Exception as e:
            logger.error(f"Failed to load GLiNER model: {e}")
            raise

    def extract_entities(self, text: str, threshold: float = 0.5) -> dict[str, Any]:
        if not text or not text.strip():
            return {}
        try:
            entities = self.model.predict_entities(text, self.entity_labels, threshold=threshold)
            result = self._process_gliner_entities(entities)
            logger.debug(f"GLiNER extracted {len(entities)} entities: {result}")
            return result

        except Exception as e:
            logger.error(f"GLiNER extraction failed: {e}")
            return {}

    def _process_gliner_entities(self, entities: list[dict]) -> dict[str, Any]:

        result = {}

        for entity in entities:
            label = entity["label"].lower()
            text = entity["text"].strip()
            score = entity["score"]

            if label == "street address" and score > 0.6:
                result["street_address"] = text
            elif label == "city" and score > 0.7:
                result["city"] = text
            elif label == "country" and score > 0.7:
                result["country"] = text
            elif label == "postal code" and score > 0.8:

                postal_clean = REG_EXPS["only_digits"].sub("", text)
                if len(postal_clean) == 4:
                    result["postal_code"] = postal_clean
            elif label == "phone number" and score > 0.6:
                if "phones" not in result:
                    result["phones"] = []
                phone_clean = self._normalize_phone(text)
                if phone_clean is not None and phone_clean not in result["phones"]:
                    result["phones"].append(phone_clean)
            elif label == "email" and score > 0.9:
                result["email"] = text
            elif label == "website" and score > 0.7:
                result["website"] = self._normalize_website(text)

        return result

    def _normalize_phone(self, phone: str) -> str | None:
        if "/" in phone:
            phone = f"359{phone}"
        cleaned = REG_EXPS["only_digits"].sub("", phone)
        cleaned = REG_EXPS["del_symbols"].sub("", cleaned)
        if len(cleaned) >= 8:
            return f"+{cleaned}"
        return None

    def _normalize_website(self, website: str) -> str | None:
        """Нормализация веб-сайта"""
        website = website.strip()

        # Добавляем протокол если нужно
        if website.startswith("www."):
            return "http://" + website
        elif not website.startswith(("http://", "https://")):
            return "http://" + website

        return website

    def get_supported_entities(self) -> list[str]:
        return self.entity_labels


class ContactInfoExtractor:

    def __init__(self, model: BaseNERModel):
        self.model = model

    def extract_all_info(self, company_name: str, contact_text: str) -> dict[str, Any]:

        result = {
            "company_name": company_name,
            "phones": [],
            "website": None,
            "email": None,
            "street_address": None,
            "country": None,
            "city": None,
            "postal_code": None,
        }

        try:
            ner_entities = self.model.extract_entities(contact_text)
            result.update(ner_entities)
            self.extract_contacts(contact_text, result)
        except Exception as e:
            logger.error(f"Error in contact info extraction: {e}")

        return result

    def extract_contacts(self, text: str, result: dict[str, Any]):

        if result.get("email") is None:
            email_match = REG_EXPS["email"].search(text)
            if email_match:
                result["email"] = email_match.group(0)

        if len(result.get("phones", [])) == 0:

            phone_matches = REG_EXPS["phones"].findall(text)
            if phone_matches:
                phones_1 = (f"359{phone}" if "/" in phone else phone for phone in phone_matches)
                phones_2 = (REG_EXPS["only_digits"].sub("", phone.strip()) for phone in phones_1 if phone.strip())
                phones = (REG_EXPS["del_symbols"].sub("", phone.strip()) for phone in phones_2)
                result["phones"] = [f"+{phone}" for phone in phones]

        if result.get("website") is None:

            website_match = REG_EXPS["website"].search(text)
            if website_match:
                website = website_match.group(1)
                if website.startswith("www."):
                    website = "http://" + website
                result["website"] = website

        if result.get("postal_code") is None:
            for pattern in REG_EXPS["postal_code"]:
                match = pattern.search(text)
                if not match:
                    continue
                postal_code = match.group(1)
                result["postal_code"] = postal_code
                break


def create_session() -> requests.Session:

    session = requests.Session()
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    session.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"})

    return session


def scrape_fsc_companies(model: BaseNERModel) -> pd.DataFrame:

    logger.info("Starting NER-first web scraping...")
    session = create_session()
    extractor = ContactInfoExtractor(model)
    try:
        response = session.get(FSC_INVEST_FIRMS_URL, timeout=30)
        response.raise_for_status()
    except requests.RequestException as e:
        logger.error(f"Failed to fetch webpage: {e}")
        return pd.DataFrame()

    soup = BeautifulSoup(response.content, "html.parser")
    companies_data = []

    table = soup.find("table")
    if not table:
        logger.error("No table found on the webpage")
        return pd.DataFrame()

    rows = table.find_all("tr")[1:]

    for i, row in tqdm.tqdm(enumerate(rows), total=len(rows)):
        valid = True
        try:
            cells = row.find_all("td")
            if len(cells) < 2:
                continue
            company_name = cells[0].get_text(strip=True)
            contact_text = cells[1].get_text(separator="\n").strip()
            company_data = extractor.extract_all_info(company_name, contact_text)

            validated_company = CompanyContactInfo(**company_data)
            company_data = validated_company.model_dump()
        except ValidationError as e:
            logger.warning(f"Validation failed for {company_name}: {e}")
            valid = False
        except Exception as e:
            logger.error(f"Error processing row {i}: {e}")
            company_data = {
                "company_name": company_name,
                "phones": [],
                "website": None,
                "email": None,
                "street_address": None,
                "country": None,
                "city": None,
                "postal_code": None,
            }
            valid = False

        company_data["valid"] = valid
        companies_data.append(company_data)

    logger.info(f"Successfully processed {len(companies_data)} companies with NER")
    return pd.DataFrame(companies_data)


def main():

    model = GlinerNERModel()
    df = scrape_fsc_companies(model)

    if df.empty:
        logger.error("No data was collected")
        return

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    logger.info("NER-based scraping completed successfully!")
    logger.info(f"Total companies processed: {len(df)}")
    logger.info(f"Data saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
