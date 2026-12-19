"""
LLM-Enhanced Meeting Intelligence Module.
Uses Google Gemini (or OpenAI) to extract structured Meeting Minutes (MOM),
Executive Summary, Action Items with Assignees/Deadlines, and Key Decisions.
"""
from typing import Dict, Any, List, Optional
import json
import re
import os


class LLMMeetingSummarizer:
    """Generative LLM summarizer producing structured meeting intelligence."""

    def __init__(self, api_key: Optional[str] = None, provider: str = "gemini", model_name: str = "gemini-1.5-flash"):
        self.provider = provider.lower()
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.model_name = model_name

    def summarize(self, transcript: str) -> Dict[str, Any]:
        """
        Generate structured meeting intelligence from transcript.
        Returns a dictionary with executive_summary, topics, decisions, and action_items.
        """
        if not self.api_key:
            raise ValueError(
                "API Key not provided. Please enter a Google Gemini API Key in the sidebar "
                "or set GEMINI_API_KEY in your environment."
            )

        if self.provider == "gemini":
            return self._summarize_with_gemini(transcript)
        elif self.provider == "openai":
            return self._summarize_with_openai(transcript)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    def _summarize_with_gemini(self, transcript: str) -> Dict[str, Any]:
        """Calls Google Generative AI (Gemini)."""
        import google.generativeai as genai

        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(self.model_name)

        prompt = f"""
You are an expert executive meeting assistant and NLP summarizer.
Analyze the following meeting transcript thoroughly and output a clean, valid JSON object containing:
1. "title": A concise descriptive title of the meeting.
2. "executive_summary": A 2-3 paragraph executive summary outlining the purpose, core discussion, and primary outcomes.
3. "key_topics": An array of objects, each with "topic" (string) and "points" (array of key discussion bullets).
4. "decisions": An array of strings representing final decisions agreed upon.
5. "action_items": An array of objects, each containing:
   - "task": specific action item description
   - "assignee": name of responsible person (or "Unassigned" if not specified)
   - "deadline": date or timeline mentioned (or "Not specified")
   - "priority": "High", "Medium", or "Low"
6. "open_questions": An array of unresolved questions or follow-up items.

Output ONLY valid JSON, with NO surrounding markdown or text. Do not wrap in ```json ``` blocks.

Meeting Transcript:
{transcript}
"""
        response = model.generate_content(prompt)
        text_response = response.text.strip()

        # Clean any accidental markdown code fence formatting
        if text_response.startswith("```json"):
            text_response = text_response[7:]
        elif text_response.startswith("```"):
            text_response = text_response[3:]
        if text_response.endswith("```"):
            text_response = text_response[:-3]
        text_response = text_response.strip()

        try:
            data = json.loads(text_response)
            return data
        except Exception as e:
            # Fallback regex parsing if JSON formatting is slightly off
            print(f"[LLM] JSON parse error: {e}. Raw response: {text_response[:200]}")
            return {
                "title": "Meeting Summary",
                "executive_summary": text_response,
                "key_topics": [],
                "decisions": [],
                "action_items": [],
                "open_questions": []
            }

    def _summarize_with_openai(self, transcript: str) -> Dict[str, Any]:
        """Optional OpenAI integration if user prefers OpenAI."""
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key)

        system_prompt = (
            "You are an expert executive meeting assistant. "
            "Analyze meeting transcripts and return structured JSON with: "
            "title, executive_summary, key_topics (array of {topic, points}), "
            "decisions (array), action_items (array of {task, assignee, deadline, priority}), "
            "and open_questions (array)."
        )

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Meeting Transcript:\n{transcript}"}
            ]
        )
        content = response.choices[0].message.content
        return json.loads(content)
