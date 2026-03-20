import unittest
import os
import re
from unittest.mock import patch, MagicMock
from vlm_anomaly_detection import parse_logs, detect_anomaly

class TestVLMAnomalyDetection(unittest.TestCase):
    
    def setUp(self):
        self.test_log_file = "test_server_logs.txt"
        with open(self.test_log_file, "w") as f:
            f.write("2026-03-19 12:55:01 [INFO] Server started.\n")
            f.write("2026-03-19 13:02:10 [ERROR] Database timeout.\n")
            f.write("2026-03-19 13:02:15 [CRITICAL] System failure.\n")
            
        self.test_image_path = "test_dashboard.jpg"
        # We don't need a real image for mocked tests
        
    def tearDown(self):
        if os.path.exists(self.test_log_file):
            os.remove(self.test_log_file)
            
    def test_parse_logs_identifies_errors(self):
        error_logs = parse_logs(self.test_log_file)
        self.assertEqual(len(error_logs), 2)
        self.assertTrue(any("ERROR" in log for log in error_logs))
        self.assertTrue(any("CRITICAL" in log for log in error_logs))
        
    def test_parse_logs_handles_empty_file(self):
        empty_log = "empty_logs.txt"
        with open(empty_log, "w") as f:
            pass
        error_logs = parse_logs(empty_log)
        self.assertEqual(len(error_logs), 0)
        os.remove(empty_log)

    @patch('vlm_anomaly_detection.BlipProcessor.from_pretrained')
    @patch('vlm_anomaly_detection.BlipForQuestionAnswering.from_pretrained')
    @patch('vlm_anomaly_detection.Image.open')
    def test_detect_anomaly_positive(self, mock_image_open, mock_model_from_pretrained, mock_processor_from_pretrained):
        # Setup mocks
        mock_processor = MagicMock()
        mock_processor.decode.return_value = "yes"
        mock_processor_from_pretrained.return_value = mock_processor
        
        mock_model = MagicMock()
        mock_model.generate.return_value = [MagicMock()]
        mock_model_from_pretrained.return_value = mock_model
        
        mock_image = MagicMock()
        mock_image_open.return_value.convert.return_value = mock_image
        
        # Test
        result = detect_anomaly("dummy_path.jpg")
        self.assertTrue(result)
        
    @patch('vlm_anomaly_detection.BlipProcessor.from_pretrained')
    @patch('vlm_anomaly_detection.BlipForQuestionAnswering.from_pretrained')
    @patch('vlm_anomaly_detection.Image.open')
    def test_detect_anomaly_negative(self, mock_image_open, mock_model_from_pretrained, mock_processor_from_pretrained):
        # Setup mocks
        mock_processor = MagicMock()
        mock_processor.decode.return_value = "no"
        mock_processor_from_pretrained.return_value = mock_processor
        
        mock_model = MagicMock()
        mock_model.generate.return_value = [MagicMock()]
        mock_model_from_pretrained.return_value = mock_model
        
        mock_image = MagicMock()
        mock_image_open.return_value.convert.return_value = mock_image
        
        # Test
        result = detect_anomaly("dummy_path.jpg")
        self.assertFalse(result)

if __name__ == "__main__":
    unittest.main()
