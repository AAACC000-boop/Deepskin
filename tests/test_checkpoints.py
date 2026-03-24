# -*- coding: utf-8 -*-
"""
Tests for deepskin.checkpoints module.

Note: These tests mock external dependencies (gdown, file system).
"""

import os
import pytest
from unittest import mock

from deepskin.checkpoints import download_model_weights


class TestDownloadModelWeights:
    """Tests for download_model_weights function."""
    
    @mock.patch('deepskin.checkpoints.gdown.download')
    @mock.patch('deepskin.checkpoints.os.path.exists')
    @mock.patch('deepskin.checkpoints.ZipFile')
    @mock.patch('deepskin.checkpoints.os.makedirs')
    @mock.patch('deepskin.checkpoints.os.rename')
    @mock.patch('deepskin.checkpoints.os.remove')
    def test_download_success(self, mock_remove, mock_rename, mock_makedirs, 
                              mock_zipfile, mock_exists, mock_download):
        """Test successful download and extraction."""
        # Setup mocks
        mock_exists.side_effect = [True, True]  # zip exists, then h5 exists after extraction
        mock_zipper = mock.MagicMock()
        mock_zipfile.return_value.__enter__ = mock.MagicMock(return_value=mock_zipper)
        mock_zipfile.return_value.__exit__ = mock.MagicMock(return_value=False)
        
        # Should not raise
        download_model_weights('test_id', 'test_model')
        
        # Verify download was called
        mock_download.assert_called_once()
        
    @mock.patch('deepskin.checkpoints.gdown.download')
    @mock.patch('deepskin.checkpoints.os.path.exists')
    @mock.patch('sys.stdout', new_callable=mock.MagicMock)
    def test_download_failure(self, mock_stdout, mock_exists, mock_download):
        """Test handling of download failure."""
        # Setup mocks - download fails (file doesn't exist after download)
        mock_exists.return_value = False
        mock_download.return_value = None
        
        # Should handle gracefully (print error and return)
        download_model_weights('test_id', 'test_model')
        
        # Verify download was attempted
        mock_download.assert_called_once()
        
    @mock.patch('deepskin.checkpoints.gdown.download')
    @mock.patch('deepskin.checkpoints.os.path.exists')
    @mock.patch('deepskin.checkpoints.ZipFile')
    @mock.patch('deepskin.checkpoints.os.makedirs')
    @mock.patch('deepskin.checkpoints.os.rename')
    @mock.patch('deepskin.checkpoints.os.remove')
    def test_download_creates_checkpoints_dir(self, mock_remove, mock_rename, mock_makedirs,
                                               mock_zipfile, mock_exists, mock_download):
        """Test that download creates checkpoints directory."""
        mock_exists.side_effect = [True, True]
        mock_zipper = mock.MagicMock()
        mock_zipfile.return_value.__enter__ = mock.MagicMock(return_value=mock_zipper)
        mock_zipfile.return_value.__exit__ = mock.MagicMock(return_value=False)
        
        download_model_weights('test_id', 'test_model')
        
        # Verify checkpoints directory is created
        mock_makedirs.assert_called_once()
        call_args = mock_makedirs.call_args
        assert call_args[1]['exist_ok'] is True
        
    @mock.patch('deepskin.checkpoints.gdown.download')
    @mock.patch('deepskin.checkpoints.os.path.exists')
    @mock.patch('deepskin.checkpoints.ZipFile')
    @mock.patch('deepskin.checkpoints.os.makedirs')
    @mock.patch('deepskin.checkpoints.os.rename')
    @mock.patch('deepskin.checkpoints.os.remove')
    def test_download_extracts_zip(self, mock_remove, mock_rename, mock_makedirs,
                                   mock_zipfile, mock_exists, mock_download):
        """Test that zip file is extracted."""
        mock_exists.side_effect = [True, True]
        mock_zipper = mock.MagicMock()
        mock_zipfile.return_value.__enter__ = mock.MagicMock(return_value=mock_zipper)
        mock_zipfile.return_value.__exit__ = mock.MagicMock(return_value=False)
        
        download_model_weights('test_id', 'test_model')
        
        # Verify zip was extracted
        mock_zipper.extractall.assert_called_once_with('.')
        
    @mock.patch('deepskin.checkpoints.gdown.download')
    @mock.patch('deepskin.checkpoints.os.path.exists')
    @mock.patch('deepskin.checkpoints.ZipFile')
    @mock.patch('deepskin.checkpoints.os.makedirs')
    @mock.patch('deepskin.checkpoints.os.rename')
    @mock.patch('deepskin.checkpoints.os.remove')
    def test_download_cleans_up(self, mock_remove, mock_rename, mock_makedirs,
                                mock_zipfile, mock_exists, mock_download):
        """Test that zip file is cleaned up after extraction."""
        mock_exists.side_effect = [True, True]
        mock_zipper = mock.MagicMock()
        mock_zipfile.return_value.__enter__ = mock.MagicMock(return_value=mock_zipper)
        mock_zipfile.return_value.__exit__ = mock.MagicMock(return_value=False)
        
        download_model_weights('test_id', 'test_model')
        
        # Verify zip file is removed
        mock_remove.assert_called_once()
