import requests
import datetime
import re
from typing import Dict, Any, List, Set


class APIFetchCollector:
    """Fetch and normalize data from external APIs into a consistent format."""

    def __init__(self):
        self.session = requests.Session()
        # Common stop words to filter out
        self.stop_words = {
            'what', 'is', 'are', 'how', 'can', 'does', 'do', 'will', 'would',
            'could', 'should', 'the', 'a', 'an', 'and', 'or', 'but', 'in',
            'on', 'at', 'to', 'for', 'of', 'with', 'by', 'about', 'into',
            'through', 'during', 'before', 'after', 'above', 'below', 'up',
            'down', 'out', 'off', 'over', 'under', 'again', 'further',
            'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
            'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
            'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same',
            'so', 'than', 'too', 'very', 'can', 'will', 'just'
        }

    def _extract_keywords(self, query: str, max_keywords: int = 3) -> List[str]:
        """Extract meaningful keywords from a query string."""
        # Convert to lowercase and remove punctuation
        clean_query = re.sub(r'[^\w\s]', '', query.lower())

        # Split into words
        words = clean_query.split()

        # Filter out stop words and short words
        keywords = [
            word for word in words
            if word not in self.stop_words and len(word) > 2
        ]

        # Return up to max_keywords
        return keywords[:max_keywords]

    def _get_search_term(self, query: str) -> str:
        """Convert query to search term by extracting keywords."""
        keywords = self._extract_keywords(query)
        return ' '.join(keywords) if keywords else query

    def _get_metadata(self, source: str, params: Dict[str, Any], original_query: str = None) -> Dict[str, Any]:
        """Generate metadata similar to user_uploads.py"""
        metadata = {
            "source": source,
            "fetched_at": datetime.datetime.now(datetime.UTC).isoformat(),
            "parameters": params,
        }
        if original_query:
            metadata["original_query"] = original_query
            metadata["extracted_keywords"] = self._extract_keywords(original_query)
        return metadata

    def fetch_clinical_trials(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        """Fetch clinical trials data. Can accept full query or keywords."""
        search_term = self._get_search_term(query)

        base_url = "https://clinicaltrials.gov/api/v2/studies"
        params = {
            "query.cond": search_term,
            "countTotal": "true",
            "fields": "NCTId,BriefTitle,Condition,OverallStatus",
            "pageSize": max_results,
            "sort": "LastUpdatePostDate:desc"
        }
        r = self.session.get(base_url, params=params)
        r.raise_for_status()
        data = r.json()

        # Extract content in structured way
        studies = data.get("studies", [])
        formatted_studies = self.format_clinical_trials(studies)

        metadata = self._get_metadata("clinicaltrials_gov", params, query)
        return {
            "metadata": metadata,
            "content": formatted_studies
        }

    # def fetch_pubmed(self, query: str, max_results: int = 5) -> Dict[str, Any]:
    #     """Fetch PubMed data. Can accept full query or keywords."""
    #     search_term = self._get_search_term(query)
    #
    #     search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    #     fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    #
    #     search_params = {"db": "pubmed", "term": search_term, "retmax": max_results, "retmode": "json"}
    #     search_res = self.session.get(search_url, params=search_params)
    #     search_res.raise_for_status()
    #     search_data = search_res.json()
    #
    #     ids = search_data.get("esearchresult", {}).get("idlist", [])
    #     fetch_params = {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}
    #     fetch_res = self.session.get(fetch_url, params=fetch_params)
    #     fetch_res.raise_for_status()
    #     study_data = fetch_res.text
    #
    #     metadata = self._get_metadata("pubmed", search_params, query)
    #     return {
    #         "metadata": metadata,
    #         "content": {
    #             "ids": ids,
    #             "records_xml": study_data,
    #         }
    #     }

    # def fetch_fda_events(self, query: str, max_results: int = 5) -> Dict[str, Any]:
    #     """Fetch FDA adverse events data. Can accept full query or keywords."""
    #     search_term = self._get_search_term(query)
    #
    #     base_url = "https://api.fda.gov/drug/event.json"
    #     params = {"search": f"patient.drug.medicinalproduct:{search_term}", "limit": max_results}
    #     r = self.session.get(base_url, params=params)
    #     r.raise_for_status()
    #     data = r.json()
    #
    #     metadata = self._get_metadata("fda", params, query)
    #     return {
    #         "metadata": metadata,
    #         "content": data.get("results", [])
    #     }

    def format_clinical_trials(self, studies_list):
        """
        Format clinical trial data to match the expected structure,
        adding checks for optional fields like phase and intervention.
        """
        formatted_trials = []

        for trial in studies_list:  # Direct iteration over the list
            protocol = trial.get('protocolSection', {})

            # Extract data from nested modules
            identification = protocol.get('identificationModule', {})
            status = protocol.get('statusModule', {})
            conditions = protocol.get('conditionsModule', {})
            design = protocol.get('designModule', {})
            arms_interventions = protocol.get('armsInterventionsModule', {})

            # Phase (may be nested under designModule)
            phase = design.get('phases')
            if isinstance(phase, list):
                phase = ', '.join(phase)
            elif not phase:
                phase = 'N/A'

            # Intervention (may be inside armsInterventionsModule)
            interventions = arms_interventions.get('interventions')
            if isinstance(interventions, list):
                intervention_names = [
                    i.get('name', 'N/A') for i in interventions if isinstance(i, dict)
                ]
                intervention = ', '.join(intervention_names) if intervention_names else 'N/A'
            else:
                intervention = 'N/A'

            # Format the trial data
            formatted_trial = {
                'nctId': identification.get('nctId', 'N/A'),
                'title': identification.get('briefTitle', 'N/A'),
                'status': status.get('overallStatus', 'N/A'),
                'phase': phase,
                'condition': ', '.join(conditions.get('conditions', ['N/A'])),
                'intervention': intervention,
                'summary': identification.get('briefTitle', 'N/A')  # Using title as summary since summary not available
            }

            formatted_trials.append(formatted_trial)

        return formatted_trials


# Example usage:
if __name__ == "__main__":
    collector = APIFetchCollector()

    # These will all extract "cancer" as the keyword
    queries = [
        "What is cancer?",
        "Tell me about cancer treatment",
        "How does cancer develop?",
        "cancer"  # Direct keyword also works
    ]

    for query in queries:
        print(f"\nQuery: '{query}'")
        keywords = collector._extract_keywords(query)
        search_term = collector._get_search_term(query)
        print(f"Extracted keywords: {keywords}")
        print(f"Search term: '{search_term}'")

    # Example API call
    result = collector.fetch_clinical_trials("What is cancer treatment?")
    print(result['content'])
