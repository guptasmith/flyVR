from subprocess import Popen, PIPE, STDOUT
import time

for i in range(9):
    try:
        p = Popen(['python','matrix.py'], stdout=PIPE, stdin=PIPE, stderr=STDOUT)    
        grep_stdout = p.communicate(input=b'\nIAA\n')[0]
        print(grep_stdout.decode())
        time.sleep(120)
    except KeyboardInterrupt:
        pass
