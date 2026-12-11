"""Resume the unchanged experiment with a UTF-8 BOM tolerant baseline CSV reader."""
import csv
from types import SimpleNamespace
import campaign

def baseline_reader(stream):
    reader=csv.DictReader(stream)
    reader.fieldnames=[field.lstrip('\ufeff') for field in reader.fieldnames]
    return reader

if __name__=='__main__':
    campaign.csv=SimpleNamespace(DictReader=baseline_reader,DictWriter=csv.DictWriter)
    campaign.main()

