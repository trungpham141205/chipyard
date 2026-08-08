if {$argc != 1} {
  puts stderr "Usage: vivado -mode batch -source program_arty100t.tcl -tclargs <bitstream>"
  exit 2
}

set bitstream [file normalize [lindex $argv 0]]
if {![file exists $bitstream]} {
  puts stderr "Bitstream not found: $bitstream"
  exit 2
}

open_hw_manager
connect_hw_server
open_hw_target

set devices [get_hw_devices -quiet xc7a100t_0]
if {[llength $devices] != 1} {
  puts stderr "Expected one xc7a100t_0 device, found: [get_hw_devices]"
  close_hw_manager
  exit 3
}

set device [lindex $devices 0]
current_hw_device $device
refresh_hw_device -update_hw_probes false $device
set_property PROGRAM.FILE $bitstream $device
program_hw_devices $device
refresh_hw_device -update_hw_probes false $device

puts "PROGRAMMED_OK device=$device bitstream=$bitstream"
close_hw_manager
