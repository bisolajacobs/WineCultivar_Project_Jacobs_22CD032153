import os
import pandas as pd
from flask import Flask, render_template, request, jsonify
from model import WineCultivarModel

# App Configuration
server = Flask(__name__)
analytics_core = WineCultivarModel()

def verify_assets():
    """Ensures the predictive engine is loaded and ready."""
    if not analytics_core.load_model():
        print("Analytics binary not found. Initiating training...")
        from model import train_and_save_model
        train_and_save_model()
        analytics_core.load_model()

# Execute model verification
verify_assets()

@server.route('/')
def home_portal():
    """Serves the chemical diagnostics dashboard."""
    return render_template(
        'index.html', 
        feature_names=analytics_core.feature_names
    )

@server.route('/analyze-vintage', methods=['POST'])
def process_chemical_profile():
    """Parses chemical markers to identify wine cultivars."""
    try:
        req_data = request.get_json() or {}
        validated_metrics = {}

        # Attribute validation loop
        for trait in analytics_core.feature_names:
            if trait not in req_data:
                return jsonify({'success': False, 'info': f'Missing: {trait}'}), 400
            
            try:
                reading = float(req_data[trait])
                if reading < 0:
                    raise ValueError
                validated_metrics[trait] = reading
            except (ValueError, TypeError):
                return jsonify({'success': False, 'info': f'Invalid value: {trait}'}), 400

        # Run multi-class classification
        # 
        prediction_idx, confidence_array = analytics_core.predict(validated_metrics)

        # Build detailed response object
        label_id = int(prediction_idx) + 1
        
        return jsonify({
            'status': 'complete',
            'report': {
                'cultivar_index': label_id,
                'cultivar_name': f'Variety Group {label_id}',
                'primary_confidence': round(float(confidence_array[prediction_idx]) * 100, 2),
                'probability_distribution': {
                    f'Variety_{i+1}': round(float(p) * 100, 2) 
                    for i, p in enumerate(confidence_array)
                },
                'conclusion': f'Diagnostic matches Cultivar {label_id}'
            }
        })

    except Exception as error:
        return jsonify({'status': 'failure', 'details': str(error)}), 500

@server.route('/get-benchmarks')
def fetch_reference_data():
    """Retrieves standard chemical signatures from the dataset for UI testing."""
    try:
        csv_path = os.path.join(os.path.dirname(__file__), 'data', 'wine.csv')
        df_source = pd.read_csv(csv_path)

        # Dictionary comprehension for random class sampling
        # 
        reference_samples = {
            f'type_{c + 1}': df_source[df_source['cultivar'] == c]
                             .sample(1)
                             .drop(columns=['cultivar'])
                             .iloc[0].to_dict()
            for c in [0, 1, 2]
        }

        return jsonify({
            'success': True,
            'samples': reference_samples
        })
    except Exception as exc:
        return jsonify({'success': False, 'message': str(exc)})

if __name__ == '__main__':
    # Listen on dynamic port for cloud deployment (Render/Heroku)
    port_assignment = int(os.environ.get("PORT", 5010))
    server.run(host='0.0.0.0', port=port_assignment)