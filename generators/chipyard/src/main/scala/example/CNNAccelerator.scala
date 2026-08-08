package chipyard.example

import chisel3._
import chisel3.util._
import chisel3.experimental.BaseModule
import freechips.rocketchip.subsystem.BaseSubsystem
import org.chipsalliance.cde.config.{Config, Field, Parameters}
import freechips.rocketchip.diplomacy._
import freechips.rocketchip.regmapper.{HasRegMap, RegField}
import freechips.rocketchip.tilelink._

case class CNNParams(address: BigInt = 0x64003000L)
case object CNNKey extends Field[Option[CNNParams]](None)

class CNNAcceleratorIO extends Bundle {
  val clock = Input(Clock())
  val reset = Input(Bool())

  val command_valid = Input(Bool())
  val command = Input(UInt(32.W))
  val command_ready = Output(Bool())

  val weight_valid = Input(Bool())
  val weight_data = Input(UInt(20.W))
  val weight_ready = Output(Bool())

  val sample_valid = Input(Bool())
  val sample_data = Input(UInt(8.W))
  val sample_ready = Output(Bool())

  val status = Output(UInt(32.W))
  val result = Output(UInt(32.W))
  val weight_count = Output(UInt(32.W))
  val sample_count = Output(UInt(32.W))
  val cycle_count = Output(UInt(32.W))
}

trait HasCNNAcceleratorIO extends BaseModule {
  val io = IO(new CNNAcceleratorIO)
}

class CNNAcceleratorBlackBox extends BlackBox with HasBlackBoxResource
    with HasCNNAcceleratorIO {
  addResource("/vsrc/CNN_System_Top.sv")
  addResource("/vsrc/CNNAcceleratorBlackBox.sv")
}

trait CNNAcceleratorModule extends HasRegMap {
  implicit val p: Parameters
  def params: CNNParams
  val clock: Clock
  val reset: Reset

  val command = Wire(Decoupled(UInt(32.W)))
  val weight = Wire(Decoupled(UInt(20.W)))
  val sample = Wire(Decoupled(UInt(8.W)))

  val impl = Module(new CNNAcceleratorBlackBox)
  impl.io.clock := clock
  impl.io.reset := reset.asBool

  impl.io.command_valid := command.valid
  impl.io.command := command.bits
  command.ready := impl.io.command_ready

  impl.io.weight_valid := weight.valid
  impl.io.weight_data := weight.bits
  weight.ready := impl.io.weight_ready

  impl.io.sample_valid := sample.valid
  impl.io.sample_data := sample.bits
  sample.ready := impl.io.sample_ready

  regmap(
    0x00 -> Seq(RegField.w(32, command)),
    0x04 -> Seq(RegField.r(32, impl.io.status)),
    0x08 -> Seq(RegField.w(20, weight)),
    0x0c -> Seq(RegField.w(8, sample)),
    0x10 -> Seq(RegField.r(32, impl.io.result)),
    0x14 -> Seq(RegField.r(32, impl.io.weight_count)),
    0x18 -> Seq(RegField.r(32, impl.io.sample_count)),
    0x1c -> Seq(RegField.r(32, impl.io.cycle_count))
  )
}

class CNNTL(params: CNNParams, beatBytes: Int)(implicit p: Parameters)
    extends TLRegisterRouter(
      params.address,
      "cnn-accelerator",
      Seq("trungpham,cnn-accelerator0"),
      beatBytes = beatBytes)(
      new TLRegBundle(params, _))(
      new TLRegModule(params, _, _) with CNNAcceleratorModule)

trait CanHavePeripheryCNN { this: BaseSubsystem =>
  private val portName = "cnn-accelerator"
  val cnn = p(CNNKey).map { params =>
    val cnn = LazyModule(new CNNTL(params, pbus.beatBytes)(p))
    pbus.coupleTo(portName) {
      cnn.node := TLFragmenter(pbus.beatBytes, pbus.blockBytes) := _
    }
    cnn
  }
}

class WithCNNAccelerator(address: BigInt = 0x64003000L)
    extends Config((site, here, up) => {
      case CNNKey => Some(CNNParams(address))
    })
