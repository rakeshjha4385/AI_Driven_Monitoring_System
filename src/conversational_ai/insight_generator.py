from openai import OpenAI


class InsightGenerator:

    def __init__(self, api_key):
        self.client = OpenAI(api_key=api_key)

    def generate_insight(self, anomaly_details):

        prompt = f"""
        Explain the following anomaly in enterprise-friendly language:

        {anomaly_details}
        """

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        return response.choices[0].message.content