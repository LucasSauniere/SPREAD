#!/bin/bash

# Kill all background jobs
kill $(jobs -p)

# Kill all processes owned by the current user
pkill -u $USER

# Force kill any remaining processes owned by the user
pkill -9 -u $USER

echo "All jobs and processes for user $USER have been terminated."
