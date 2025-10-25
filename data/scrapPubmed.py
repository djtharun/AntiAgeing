from Bio import Entrez
Entrez.email = "djtharun17official@gmail.com"
handle = Entrez.esearch(db="pubmed", term="senescence AND human", retmax=100)
ids = Entrez.read(handle)["IdList"]
handle = Entrez.efetch(db="pubmed", id=",".join(ids), rettype="abstract", retmode="text")
print(handle.read())
