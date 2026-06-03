"""Quick test script to debug the analyze endpoint."""
import sys, json, traceback
sys.path.insert(0, '/Users/rafal/repos/mmp-adme-database/webapp')

import app as webapp

webapp.load_transforms()
print(f"Fragment index: {len(webapp._fragment_index)} entries")
# Import needed functions
from app import (mol_to_svg, compute_properties, predict_adme,
                 fragment_molecule, find_matching_transforms,
                 group_transforms_cross_endpoint, search_mmps_exact, app)
from rdkit import Chem

# Test step by step
smiles = 'CC(C)Cc1ccc(C(C)C(=O)O)cc1'
print(f"\nTesting: {smiles}")

try:
    mol = Chem.MolFromSmiles(smiles)
    canonical = Chem.MolToSmiles(mol)
    print(f"Canonical: {canonical}")
except Exception as e:
    print(f"Canonicalize error: {e}")
    traceback.print_exc()

try:
    svg = mol_to_svg(canonical)
    print(f"SVG: {len(svg)} chars" if svg else "SVG: None")
except Exception as e:
    print(f"SVG error: {e}")
    traceback.print_exc()

try:
    props = compute_properties(canonical)
    print(f"Properties: {props}")
except Exception as e:
    print(f"Properties error: {e}")
    traceback.print_exc()

try:
    predictions = predict_adme(canonical)
    print(f"Predictions: {len(predictions)} endpoints")
    for ep, p in list(predictions.items())[:2]:
        print(f"  {ep}: {p}")
except Exception as e:
    print(f"Predictions error: {e}")
    traceback.print_exc()

try:
    fragments = fragment_molecule(canonical)
    print(f"Fragments: {len(fragments)}")
    for f in fragments[:3]:
        print(f"  {f['canonical']}")
except Exception as e:
    print(f"Fragment error: {e}")
    traceback.print_exc()

try:
    matches = find_matching_transforms(fragments, min_pairs=2)
    print(f"Matching transforms: {len(matches)}")
except Exception as e:
    print(f"Transform match error: {e}")
    traceback.print_exc()

try:
    ideas = group_transforms_cross_endpoint(matches)
    print(f"Design ideas: {len(ideas)}")
except Exception as e:
    print(f"Design ideas error: {e}")
    traceback.print_exc()

try:
    mmp_pairs = search_mmps_exact(canonical)
    print(f"MMP pairs: {list(mmp_pairs.keys())}")
except Exception as e:
    print(f"MMP search error: {e}")
    traceback.print_exc()

# Now test the full endpoint
print("\n--- Testing full /api/analyze endpoint ---")
with app.test_client() as client:
    resp = client.post('/api/analyze', json={'smiles': smiles})
    print(f"Status: {resp.status_code}")
    if resp.status_code == 200:
        data = json.loads(resp.data)
        print(f"Canonical: {data.get('canonical')}")
        print(f"Predictions: {len(data.get('predictions', {}))}")
        print(f"Design ideas: {data.get('num_design_ideas')}")
        print(f"MMP endpoints: {list(data.get('mmp_pairs', {}).keys())}")
    else:
        print(f"Error response: {resp.data.decode()[:2000]}")
