"""
================================================================================
FILE: hospital_agentic_system/utils/logger.py
================================================================================
Action logging for audit trail
Every action is logged with full audit context
================================================================================
"""

import json
import csv
import os
from datetime import datetime
from typing import Dict, List, Optional, Any
from pathlib import Path

class ActionLogger:
    """
    Comprehensive action logger for audit trail
    
    Logs every decision with:
    - Timestamp
    - Customer/Patient ID
    - Score and components
    - Path taken
    - Action dispatched
    - Outcome (when available)
    """
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        self.actions_log = []
        self.current_session = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def log_action(self, action_data: Dict) -> int:
        """
        Log a decision/action
        
        Returns:
            log_index: Index of this log entry
        """
        log_entry = {
            'log_id': len(self.actions_log),
            'timestamp': datetime.now().isoformat(),
            'session_id': self.current_session,
            **action_data
        }
        
        self.actions_log.append(log_entry)
        
        # Also write to file immediately
        self._write_to_json(log_entry)
        self._write_to_csv(log_entry)
        
        return log_entry['log_id']
    
    def update_outcome(self, log_id: int, outcome: int, feedback: str = None):
        """
        Update outcome for a logged action
        
        Args:
            log_id: The log ID from log_action
            outcome: 1 for success, 0 for failure
            feedback: Optional human feedback
        """
        for entry in self.actions_log:
            if entry.get('log_id') == log_id:
                entry['outcome'] = outcome
                entry['outcome_timestamp'] = datetime.now().isoformat()
                entry['feedback'] = feedback
                self._write_to_json(entry, update=True)
                break
    
    def _write_to_json(self, log_entry: Dict, update: bool = False):
        """Write log entry to JSON file"""
        log_file = self.log_dir / f"actions_{self.current_session}.json"
        
        existing = []
        if log_file.exists() and not update:
            with open(log_file, 'r') as f:
                existing = json.load(f)
        
        if update:
            # For updates, we need to find and replace
            if log_file.exists():
                with open(log_file, 'r') as f:
                    existing = json.load(f)
                for i, entry in enumerate(existing):
                    if entry.get('log_id') == log_entry.get('log_id'):
                        existing[i] = log_entry
                        break
        else:
            existing.append(log_entry)
        
        with open(log_file, 'w') as f:
            json.dump(existing, f, indent=2)
    
    def _write_to_csv(self, log_entry: Dict):
        """Write log entry to CSV file"""
        csv_file = self.log_dir / f"actions_{self.current_session}.csv"
        
        # Flatten the log entry for CSV
        flat_entry = self._flatten_dict(log_entry)
        
        file_exists = csv_file.exists()
        
        with open(csv_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=flat_entry.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(flat_entry)
    
    def _flatten_dict(self, d: Dict, parent_key: str = '', sep: str = '_') -> Dict:
        """Flatten nested dictionary for CSV"""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, (list, tuple)):
                items.append((new_key, str(v)))
            else:
                items.append((new_key, v))
        return dict(items)
    
    def get_logs(self, filter_by: Dict = None) -> List[Dict]:
        """Get all logs, optionally filtered"""
        if filter_by is None:
            return self.actions_log
        
        filtered = []
        for entry in self.actions_log:
            match = True
            for key, value in filter_by.items():
                if entry.get(key) != value:
                    match = False
                    break
            if match:
                filtered.append(entry)
        
        return filtered
    
    def get_logs_by_customer(self, customer_id: str) -> List[Dict]:
        """Get all logs for a specific customer/patient"""
        return self.get_logs(filter_by={'customer_id': customer_id})
    
    def get_logs_by_path(self, path: int) -> List[Dict]:
        """Get all logs for a specific routing path"""
        return self.get_logs(filter_by={'path': path})
    
    def get_success_rate(self, action_id: str = None) -> float:
        """Calculate success rate for actions"""
        logs = self.actions_log
        if action_id:
            logs = [l for l in logs if l.get('action_id') == action_id]
        
        completed = [l for l in logs if l.get('outcome') is not None]
        if not completed:
            return 0.0
        
        successes = sum(1 for l in completed if l.get('outcome') == 1)
        return successes / len(completed)
    
    def export_to_csv(self, filename: str = None) -> str:
        """Export all logs to CSV file"""
        if filename is None:
            filename = f"export_{self.current_session}.csv"
        
        filepath = self.log_dir / filename
        
        all_flat = [self._flatten_dict(entry) for entry in self.actions_log]
        
        if not all_flat:
            return str(filepath)
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_flat[0].keys())
            writer.writeheader()
            writer.writerows(all_flat)
        
        return str(filepath)
    
    def get_summary_statistics(self) -> Dict:
        """Get summary statistics of logged actions"""
        total = len(self.actions_log)
        
        if total == 0:
            return {'total_actions': 0}
        
        # Count by path
        path_counts = {}
        for entry in self.actions_log:
            path = entry.get('path')
            if path is not None:
                path_counts[path] = path_counts.get(path, 0) + 1
        
        # Count by outcome
        outcomes = {'success': 0, 'failure': 0, 'pending': 0}
        for entry in self.actions_log:
            outcome = entry.get('outcome')
            if outcome == 1:
                outcomes['success'] += 1
            elif outcome == 0:
                outcomes['failure'] += 1
            else:
                outcomes['pending'] += 1
        
        # Average score
        scores = [e.get('final_score', 0) for e in self.actions_log if e.get('final_score') is not None]
        avg_score = sum(scores) / len(scores) if scores else 0
        
        return {
            'total_actions': total,
            'path_distribution': path_counts,
            'outcome_distribution': outcomes,
            'average_score': avg_score,
            'success_rate': outcomes['success'] / (outcomes['success'] + outcomes['failure']) if (outcomes['success'] + outcomes['failure']) > 0 else 0
        }


class SystemLogger(ActionLogger):
    """Alias for ActionLogger"""
    pass