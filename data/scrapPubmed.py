import requests
import json
import time
from typing import List, Dict
import csv
from datetime import datetime
import dotenv

class AntiAgingDataExtractor:
    """Extract anti-aging research data for fine-tuning BioMistral 7B Q4"""
    
    def __init__(self, email: str):
        self.email = email
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        self.headers = {'User-Agent': 'AntiAgingDataExtractor/1.0'}
        
    def search_pubmed(self, query: str, max_results: int = 1000) -> List[str]:
        """Search PubMed for anti-aging articles"""
        search_url = f"{self.base_url}esearch.fcgi"
        params = {
            'db': 'pubmed',
            'term': query,
            'retmax': max_results,
            'retmode': 'json',
            'email': self.email,
            'sort': 'relevance'
        }
        
        print(f"Searching PubMed for: {query}")
        response = requests.get(search_url, params=params, headers=self.headers)
        
        if response.status_code == 200:
            data = response.json()
            pmids = data.get('esearchresult', {}).get('idlist', [])
            print(f"Found {len(pmids)} articles")
            return pmids
        else:
            print(f"Error searching PubMed: {response.status_code}")
            return []
    
    def fetch_article_details(self, pmids: List[str]) -> List[Dict]:
        """Fetch detailed information for articles"""
        fetch_url = f"{self.base_url}efetch.fcgi"
        articles = []
        
        # Process in batches of 200 to avoid overloading API
        batch_size = 200
        for i in range(0, len(pmids), batch_size):
            batch = pmids[i:i + batch_size]
            params = {
                'db': 'pubmed',
                'id': ','.join(batch),
                'retmode': 'xml',
                'email': self.email
            }
            
            print(f"Fetching batch {i//batch_size + 1}/{(len(pmids)-1)//batch_size + 1}")
            response = requests.get(fetch_url, params=params, headers=self.headers)
            
            if response.status_code == 200:
                articles.extend(self._parse_xml_response(response.text))
            
            time.sleep(0.34)  # NCBI rate limit: 3 requests/second
        
        return articles
    
    def _parse_xml_response(self, xml_text: str) -> List[Dict]:
        """Parse XML response from PubMed"""
        import xml.etree.ElementTree as ET
        articles = []
        
        try:
            root = ET.fromstring(xml_text)
            
            for article in root.findall('.//PubmedArticle'):
                try:
                    pmid = article.find('.//PMID').text
                    title_elem = article.find('.//ArticleTitle')
                    title = title_elem.text if title_elem is not None else ""
                    
                    abstract_elem = article.find('.//Abstract')
                    abstract = ""
                    if abstract_elem is not None:
                        abstract_texts = abstract_elem.findall('.//AbstractText')
                        abstract = " ".join([a.text for a in abstract_texts if a.text])
                    
                    # Extract keywords
                    keywords = []
                    keyword_list = article.findall('.//Keyword')
                    keywords = [kw.text for kw in keyword_list if kw.text]
                    
                    # Extract MeSH terms
                    mesh_terms = []
                    mesh_headings = article.findall('.//MeshHeading/DescriptorName')
                    mesh_terms = [mesh.text for mesh in mesh_headings if mesh.text]
                    
                    if abstract:  # Only include if abstract exists
                        articles.append({
                            'pmid': pmid,
                            'title': title,
                            'abstract': abstract,
                            'keywords': keywords,
                            'mesh_terms': mesh_terms
                        })
                except Exception as e:
                    print(f"Error parsing article: {e}")
                    continue
                    
        except ET.ParseError as e:
            print(f"XML parsing error: {e}")
        
        return articles
    
    def format_for_finetuning(self, articles: List[Dict], output_format: str = 'jsonl') -> List[Dict]:
        """Format data for BioMistral fine-tuning (instruction-response pairs)"""
        formatted_data = []
        
        instruction_templates = [
            "Summarize the key findings of this anti-aging research:",
            "What are the main conclusions of this aging study?",
            "Explain the mechanisms described in this anti-aging research:",
            "What interventions or compounds are discussed in this study?",
            "Describe the biological pathways mentioned in this aging research:"
        ]
        
        for idx, article in enumerate(articles):
            # Create instruction-response pairs
            instruction = instruction_templates[idx % len(instruction_templates)]
            context = f"Title: {article['title']}\nAbstract: {article['abstract']}"
            
            # Format for instruction fine-tuning
            formatted_data.append({
                'instruction': instruction,
                'input': context,
                'output': article['abstract'],
                'pmid': article['pmid'],
                'keywords': ', '.join(article['keywords']),
                'mesh_terms': ', '.join(article['mesh_terms'])
            })
        
        return formatted_data
    
    def save_data(self, data: List[Dict], filename: str, format_type: str = 'jsonl'):
        """Save formatted data to file"""
        if format_type == 'jsonl':
            with open(filename, 'w', encoding='utf-8') as f:
                for item in data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"Saved {len(data)} records to {filename}")
        
        elif format_type == 'csv':
            if data:
                with open(filename, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=data[0].keys())
                    writer.writeheader()
                    writer.writerows(data)
                print(f"Saved {len(data)} records to {filename}")
        
        elif format_type == 'json':
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"Saved {len(data)} records to {filename}")

def main():
    # Configuration
    EMAIL = process.env.EMAIL  # Replace with your email
    MAX_RESULTS = 500  # Adjust based on needs
    
    # Anti-aging search queries
    queries = [
        "anti-aging OR antiaging OR senescence OR longevity OR lifespan extension",
        "senolytics OR senomorphics OR cellular senescence",
        "caloric restriction OR dietary restriction AND aging",
        "NAD+ OR nicotinamide AND aging",
        "mTOR inhibition OR rapamycin AND aging",
        "telomeres AND aging",
        "mitochondria AND aging",
        "autophagy AND aging"
    ]
    
    # Initialize extractor
    extractor = AntiAgingDataExtractor(email=EMAIL)
    
    all_pmids = set()
    
    # Search for articles with multiple queries
    print("=" * 60)
    print("ANTI-AGING DATA EXTRACTION FOR BIOMISTRAL FINE-TUNING")
    print("=" * 60)
    
    for query in queries:
        pmids = extractor.search_pubmed(query, max_results=MAX_RESULTS)
        all_pmids.update(pmids)
        time.sleep(1)
    
    print(f"\nTotal unique articles found: {len(all_pmids)}")
    
    # Fetch article details
    print("\nFetching article details...")
    articles = extractor.fetch_article_details(list(all_pmids))
    print(f"Successfully fetched {len(articles)} articles with abstracts")
    
    # Format for fine-tuning
    print("\nFormatting data for fine-tuning...")
    formatted_data = extractor.format_for_finetuning(articles)
    
    # Save in multiple formats
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    extractor.save_data(formatted_data, f'antiaging_train_{timestamp}.jsonl', 'jsonl')
    extractor.save_data(formatted_data, f'antiaging_train_{timestamp}.json', 'json')
    extractor.save_data(articles, f'antiaging_raw_{timestamp}.csv', 'csv')
    
    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETE!")
    print("=" * 60)
    print(f"Total records: {len(formatted_data)}")
    print("\nFiles created:")
    print(f"  - antiaging_train_{timestamp}.jsonl (for fine-tuning)")
    print(f"  - antiaging_train_{timestamp}.json (backup)")
    print(f"  - antiaging_raw_{timestamp}.csv (raw data)")
    print("\nReady for BioMistral 7B Q4 fine-tuning!")

if __name__ == "__main__":
    main()