# Serial.py
from maix import uart
import config

def init_uart():
    """初始化串口"""
    try:
        ser = uart.UART(config.UART_PORT, config.UART_BAUD)
        print(f">>> UART Initialized: {config.UART_PORT}")
        return ser
    except Exception as e:
        print(f">>> UART Init Failed: {e}")
        return None

def send_cmd(ser, cmd):
    """发送命令到串口屏"""
    if ser:
        try:
            # 发送字符串命令给串口屏，通常以 3个 0xff 结尾
            if isinstance(cmd, str):
                data = cmd.encode('gb2312') + b'\xff\xff\xff'
            else:
                data = cmd
            ser.write(data) 
        except Exception as e:
            print(f"UART Send Err: {e}")