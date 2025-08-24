# app.py - V8 FIXED VERSION with async processing
from __future__ import annotations
import os
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import json
import logging
import time
import threading
from concurrent.futures import ThreadPoolExecutor

from emotional_protocol_adapter_v2 import process_svg_file
from integrated_v2_processor_optimized import process_with_v2_stages as process_with_neurological_engine
# Legacy batch processor - can be removed if not needed
try:
    from neurological_batch_processor import process_with_batch_neurological_engine
except ImportError:
    process_with_batch_neurological_engine = None
from emotional_engine import load_svg_polylines, SVGDocument, save_svg_polylines
from axidraw_plotter_manager import BATCH_PLOTTERS

# Configure logging
logging.basicConfig(level=logging.INFO)

# Try to import V8 hybrid engine with fallback
try:
    from hybrid_engine_v8_fixed import MuseumGradeHybridEngine
    HYBRID_AVAILABLE = True
    print("✓ V8 Fixed hybrid engine loaded")
except ImportError:
    try:
        from hybrid_engine_v8 import HybridEngineV8
        HYBRID_AVAILABLE = True
        print("⚠ Using original V8 hybrid engine (not fixed version)")
    except ImportError:
        HYBRID_AVAILABLE = False
        logging.warning("V8 hybrid engine not available, using V7 neurological")

UPLOAD_DIR = Path("uploads")
OUT_DIR = Path("generated_svgs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder='.')
CORS(app)  # Enable CORS for all routes

# Configure for large file processing
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['TIMEOUT'] = 600  # 10 minutes timeout
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0  # Disable caching for development

# Import optimizations for complex SVGs
try:
    from optimize_v8_complex import optimize_complex_strokes, COMPLEX_SVG_CONFIG
except ImportError:
    optimize_complex_strokes = None
    COMPLEX_SVG_CONFIG = {}

# Create thread pool for background processing
executor = ThreadPoolExecutor(max_workers=2)

# Global progress tracking
processing_status = {}

def load_svg_strokes(filepath):
    """Load strokes from SVG file"""
    try:
        with open(filepath, "rb") as svg_file:
            svg_bytes = svg_file.read()
        
        doc = load_svg_polylines(svg_bytes)
        strokes = []
        total_points = 0
        
        for polyline in doc.polylines:
            stroke = [(x, y) for x, y in polyline]
            # Downsample very long strokes to prevent memory issues
            if len(stroke) > 300:
                step = len(stroke) // 300
                stroke = stroke[::step]
            strokes.append(stroke)
            total_points += len(stroke)
        
        # Optimize if too complex
        if optimize_complex_strokes and total_points > 5000:
            logging.info(f"Optimizing complex drawing with {total_points} points")
            strokes = optimize_complex_strokes(strokes, max_complexity=5000)
        
        return strokes, doc
    except Exception as e:
        logging.error(f"Error loading SVG: {e}")
        return [], None

def save_strokes_svg(strokes, filepath, width=297, height=420):
    """Save strokes to SVG file"""
    try:
        # Create SVG document
        doc = SVGDocument(
            width=width,
            height=height,
            polylines=strokes,
            viewbox=f"0 0 {width} {height}"
        )
        save_svg_polylines(doc, str(filepath))
        return True
    except Exception as e:
        logging.error(f"Error saving SVG: {e}")
        return False

# Serve HTML interface
@app.route('/')
def index():
    return send_from_directory('.', 'multi_emotion_interface.html')

@app.route('/multi_emotion_interface.html')
def interface():
    return send_from_directory('.', 'multi_emotion_interface.html')

@app.route("/process_svg", methods=["POST"])
def process_svg():
    """
    ASYNC processing with progress tracking
    """
    try:
        if "svg_file" not in request.files:
            return jsonify({"error": "Missing file field 'svg_file'"}), 400
        f = request.files["svg_file"]
        
        # Add validation for empty file
        if f.filename == '':
            return jsonify({"error": "No file selected"}), 400
        
        # Check if multi-emotion mode
        mode = request.form.get("mode", "single")
        
        if mode == "multi":
            emotion1 = request.form.get("emotion1", "anxiety")
            emotion2 = request.form.get("emotion2", "melancholy")
            # Create combined emotion identifier
            emotion = f"{emotion1}+{emotion2}"
        else:
            emotion = request.form.get("emotion", "anxiety")
        
        try:
            intensity = float(request.form.get("intensity", 0.7))
        except (ValueError, TypeError):
            intensity = 0.7
        
        try:
            randomness = float(request.form.get("randomness", 0.5))
        except (ValueError, TypeError):
            randomness = 0.5
        
        try:
            stages = int(request.form.get("stages", 4))
        except (ValueError, TypeError):
            stages = 4
        
        # Generate unique job ID
        job_id = f"job_{int(time.time() * 1000)}"
        
        filename = secure_filename(f.filename or "upload.svg")
        in_path = UPLOAD_DIR / filename
        f.save(in_path)

        # Check if neurological mode is requested
        use_neurological = request.form.get("neurological", "false").lower() == "true"
        app.logger.info(f"Processing mode: {'neurological' if use_neurological else 'emotional'}")
        
        # Start processing in background
        processing_status[job_id] = {"status": "processing", "progress": 10}
        
        def process_in_background():
            try:
                processing_status[job_id]["progress"] = 20
                processing_status[job_id]["status"] = "Loading SVG..."
                
                # Load strokes
                strokes, doc = load_svg_strokes(in_path)
                
                if not strokes:
                    processing_status[job_id] = {"status": "error", "error": "No strokes found in SVG"}
                    return
                
                processing_status[job_id]["progress"] = 30
                app.logger.info(f"Loaded {len(strokes)} strokes")
                
                if use_neurological:
                    processing_status[job_id]["status"] = "Neural processing..."
                    
                    # Try V8 hybrid engine first, fall back to V7 if needed
                    engine_used = "V7"
                    metadata = {}
                    
                    if HYBRID_AVAILABLE:
                        try:
                            # Use V8 hybrid engine
                            processing_status[job_id]["status"] = "Initializing V8 engine..."
                            processing_status[job_id]["progress"] = 40
                            
                            if 'MuseumGradeHybridEngine' in globals():
                                engine = MuseumGradeHybridEngine()
                            else:
                                engine = HybridEngineV8()
                            
                            processing_status[job_id]["status"] = "Processing with V8..."
                            processing_status[job_id]["progress"] = 50
                            
                            def progress_callback(stage):
                                processing_status[job_id]["progress"] = 50 + (stage * 10)
                                processing_status[job_id]["status"] = f"Stage {stage + 1}/4..."
                            
                            # Use EXACT SAME interface as V7
                            results, metadata = engine.process_with_neurological_engine(
                                strokes=strokes,
                                emotion=emotion,
                                intensity=intensity,
                                randomness=randomness,
                                time_stages=[0, 6, 24, 168][:stages]
                            )
                            engine_used = "V8-fixed"
                            app.logger.info("V8 hybrid engine processing successful")
                            
                        except Exception as e:
                            app.logger.error(f"V8 hybrid engine failed: {e}, falling back to V7")
                            engine_used = "V7"
                            results = None
                    
                    # If V8 not available or failed, use V7
                    if engine_used == "V7" or results is None:
                        processing_status[job_id]["status"] = "Processing with V7..."
                        processing_status[job_id]["progress"] = 50
                        
                        try:
                            app.logger.info(f"Processing {len(strokes)} strokes with V7")
                            
                            # Use V7 processing
                            time_stages = [0, 6, 24, 168]
                            
                            results, metadata = process_with_neurological_engine(
                                strokes=strokes,
                                emotion=emotion.split('+')[0] if '+' in emotion else emotion,
                                intensity=intensity,
                                randomness=randomness,
                                time_stages=time_stages[:stages],
                                use_entropy=True
                            )
                            
                            app.logger.info(f"V7 processing complete: {len(results)} stages generated")
                            
                        except Exception as proc_error:
                            app.logger.error(f"V7 processing failed: {str(proc_error)}")
                            raise
                    
                    # Add engine version to metadata
                    metadata['engine_version'] = engine_used
                    
                else:
                    # Use original emotional engine
                    processing_status[job_id]["status"] = "Emotional processing..."
                    processing_status[job_id]["progress"] = 50
                    
                    app.logger.info(f"Processing with emotional engine: {emotion}")
                    files, explanation = process_svg_file(
                        input_path=str(in_path),
                        emotion=emotion,
                        intensity=intensity,
                        randomness=randomness,
                        stages=stages,
                        out_dir=str(OUT_DIR),
                    )
                    
                    processing_status[job_id] = {
                        "status": "complete",
                        "progress": 100,
                        "generated_svgs": files,
                        "explanation": explanation
                    }
                    return
                
                # Save neurological results
                processing_status[job_id]["status"] = "Saving results..."
                processing_status[job_id]["progress"] = 80
                
                files = []
                narratives = []
                timestamp = int(time.time())
                
                for i, stroke_set in enumerate(results):
                    # Progress update
                    processing_status[job_id]["progress"] = 80 + (i * 5)
                    
                    if i == 0:
                        # Stage 0: Original truth
                        out_filename = f"{timestamp}_stage0_TRUTH.svg"
                    else:
                        # Generate filename with time label
                        time_label = ["6h", "1day", "1week"][i-1] if i <= 3 else f"stage{i}"
                        out_filename = f"{timestamp}_neuro_{emotion}_{time_label}.svg"
                    
                    out_path = OUT_DIR / out_filename
                    
                    # Convert strokes back to SVG
                    if save_strokes_svg(stroke_set, out_path, doc.width if doc else 297, doc.height if doc else 420):
                        files.append(out_filename)
                    
                    # Get narrative for this stage
                    if 'stages' in metadata and i < len(metadata['stages']):
                        stage_meta = metadata['stages'][i]
                        if 'narrative' in stage_meta:
                            time_label = ["immediate", "6h", "1day", "1week"][i] if i < 4 else f"stage{i}"
                            narratives.append(f"Stage {i+1} ({time_label}): {stage_meta['narrative']}")
                
                explanation = {
                    "mode": "neurological",
                    "emotion": emotion,
                    "intensity": intensity,
                    "narratives": narratives,
                    "metadata": metadata
                }
                
                processing_status[job_id] = {
                    "status": "complete",
                    "progress": 100,
                    "generated_svgs": files,
                    "explanation": json.dumps(explanation, indent=2)
                }
                
                app.logger.info(f"Processing complete: {len(files)} files generated")
                
            except Exception as e:
                import traceback
                app.logger.error(f"Background processing error: {str(e)}\n{traceback.format_exc()}")
                processing_status[job_id] = {
                    "status": "error",
                    "error": str(e)
                }
        
        # Start background thread
        thread = threading.Thread(target=process_in_background)
        thread.start()
        
        # Return job ID immediately
        return jsonify({"job_id": job_id, "status": "processing"})
    
    except Exception as e:
        import traceback
        app.logger.error(f"Error processing SVG: {str(e)}\n{traceback.format_exc()}")
        return jsonify({"error": str(e)}), 500

@app.route("/job_status/<job_id>", methods=["GET"])
def job_status(job_id):
    """Check processing status"""
    if job_id not in processing_status:
        return jsonify({"error": "Job not found"}), 404
    
    return jsonify(processing_status[job_id])

@app.route("/svg/<path:filename>", methods=["GET"])
def serve_svg(filename):
    return send_from_directory(OUT_DIR, filename, mimetype="image/svg+xml")

# Keep all other existing routes for plotter functionality
@app.route("/detect_axidraw", methods=["GET"])
def detect_axidraw():
    """Detect available AxiDraw plotters"""
    try:
        return jsonify({"detected": True, "count": len(BATCH_PLOTTERS.plotters)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/connect_batch_plotters", methods=["POST"])
def connect_batch_plotters():
    """Connect to batch plotters"""
    try:
        BATCH_PLOTTERS.connect_all()
        return jsonify({"status": "connected", "count": len(BATCH_PLOTTERS.plotters)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/test_batch", methods=["POST"])
def test_batch():
    """Send test pattern to all plotters"""
    BATCH_PLOTTERS.test_pattern()
    return jsonify({"status": "test_pattern_sent"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8008, debug=True)