from machine import UART

uart = UART(UART.UART1, 115200)

print("K210 Ready")

while True:
    if uart.any():
        data = uart.read().decode()
        print("Received:", data)