"""Build a self-contained learned-adder explorer from tracked frozen data."""
from pathlib import Path
import json

def main():
    data=json.loads(Path('runs/serial_addition/visualization_data.json').read_text())
    template=Path('docs/adder-template.html').read_text(encoding='utf-8')
    html=template.replace('__ADDER_DATA__',json.dumps(data,separators=(',',':')))
    out=Path('docs/learned-adder.html')
    out.write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Inside a learned adder</title></head><body>'+html+'</body></html>',encoding='utf-8')
    print(out,len(html.encode()),'bytes; two models,',len(data['steps']),'checkpoints each')

if __name__=='__main__':main()
